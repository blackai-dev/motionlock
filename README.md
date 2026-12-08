<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock

**Lock character motion & camera across AI video clips — from a single reference video to 20s+ seamless films or 720° commercial outfit swaps.**

*Works on macOS & Linux (no Windows) · Free Colab T4 · CLI + MCP + Agent Skills · MIT License*

[繁體中文](README.zh-TW.md) · [Open 3D Whitebox in Colab](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) · [Architecture & Benchmarks](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [Prompt Templates](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)
[![Tests](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml)

<br>

<table>
  <tr>
    <td align="center" width="46%">
      <img src="assets/ep11_dual_world.gif" width="320" alt="3D SMPL Whitebox to Dual-World AI Video"><br>
      <sub><b>1 video → 3D whitebox → any world & 360° orbit</b></sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/v04_dual_21s_chain.jpg" width="420" alt="21s+ Seamless Multi-Act Chain on Google Flow and Muse"><br>
      <sub><b>Tail-frame chaining → >21s films on Flow & Muse</b></sub>
    </td>
  </tr>
</table>

</div>

---

## Why MotionLock?

AI video models look great for 5 seconds, then lose the camera angle, slide the character's feet, or drift into a different scene on the next clip.

MotionLock gives you **3 focused, independent workflows** — use just the one you need, or let your AI coding agent (**Claude Code / Cursor / Antigravity**) drive them via **MCP & Skills**:

| What do you want to make? | Best tool here | Needs local GPU? | Start |
|---|---|---:|---|
| **1. Turn real footage into a 3D white-model** (for Flow / Muse motion transfer) | Free Colab T4 (`GVHMR + FootLock + Blender 4.2`) | **No** | [Jump to Workflow 1](#1-real-video--3d-whitebox-free-colab) |
| **2. Chain short clips into a `>20s` consistent film** (exact last-frame + budget guard) | `chain` CLI + Stdio MCP (`gflow` / `muse`) | **No** | [Jump to Workflow 2](#2-chain-clips-into-20s-films-cli--mcp) |
| **3. 720° green-screen outfit swap & kinetic end-cards** (commercial showcase) | `tools/` + `director-prompt-core` Skill | **No** | [Jump to Workflow 3](#3-720-green-screen-swap--kinetic-title-cards) |

---

## Try It in 30 Seconds (Zero GPU, Zero Credits)

```bash
git clone https://github.com/blackai-dev/motionlock.git
cd motionlock
pip install -r requirements.txt   # just numpy + pillow (requires ffmpeg on PATH)

# 1. Preview a 3-act 22s story plan (0 credits spent)
python3 -m chain.cli run --manifest examples/story.minimal.json --out-dir out/demo --dry-run

# 2. Run the chroma-green hair/white/yellow keyer self-test
python3 tools/greenscreen_framebank.py self-test --outdir out/gs_qa
```

---

## Or Let Your AI Agent Run Everything (Recommended)

You don't need to memorize CLI flags. Connect the zero-dependency **Stdio MCP server** and copy the skills you want into your agent:

```bash
# Print ready-to-paste MCP config for Claude Code / Cursor / Antigravity
python3 -m chain.cli mcp-config
```

Included Agent Skills (`skills/`):
- [`skills/motionlock-colab-whitebox/`](skills/motionlock-colab-whitebox/SKILL.md) — End-to-end 3D whitebox generation inside Google Colab (`agy`).
- [`skills/motionlock-chain/`](skills/motionlock-chain/SKILL.md) — Multi-act `>20s` tail-frame chaining, seam QA, and stitching.
- [`skills/director-prompt-core/`](skills/director-prompt-core/SKILL.md) — Shot-table geometry, anti-trap directing rules, and moderation pre-screen.
- [`skills/acestep-colab-bgm/`](skills/acestep-colab-bgm/SKILL.md) — Royalty-free exact-BPM/duration AI BGM on free Colab T4 (ACE-Step 1.5 MIT) + lossless `-14 LUFS` MP4 mux.

---

## 1. Real Video → 3D Whitebox (Free Colab)

Extract world-grounded 3D motion (**GVHMR + automatic ground leveling + jump-preserving foot lock**) and render a 360° Blender Cycles white-model — all on a **free Google Colab T4**.

1. Click **Open In Colab**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) and pick **Runtime → T4 GPU**.
2. Upload your clip + `SMPLX_NEUTRAL.npz` (free registration at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) — never bundled per license) to Google Drive.
3. Run **Cell 1** to mount Drive & install the skill, then either invoke `/motionlock-colab-whitebox` in Colab's built-in **Antigravity CLI (`agy`)** or run **Cell 3** directly.

> Built-in T4 safeguards: `.npz` is saved to Google Drive *before* Blender starts (with a `RENDER_ONLY_NPZ` option), `STATIC_CAM=0` falls back cleanly if Colab's `pycolmap` mismatches, and Blender uses OptiX/CUDA GPU denoising (`FAST_T4=1`).

- **Recommended 100% Commercial-Free Engine (`smpl_3d/colab_whitebox_v5_free.py` — Zero SMPL-X, Zero GVHMR, Zero Registration)**:
  - Runs 100% on **Apache-2.0 + MIT** code and weights (`RTMPose-WholeBody` 133-kpt + `MediaPipe Pose Landmarker Heavy` 3D world prior + closed-form metric PnP / floor-pitch leveling + direct native **NAVER ANNY v0.6** `104`-bone whole-body & 42-kpt hand optimizer + `smpl_3d/blender_studio_anny.py`). No MPI account or `SMPLX_NEUTRAL.npz` upload required — commercial use permitted out of the box.
- **Optional Research / Post-Convert Tools (`smpl_3d/colab_convert_anny.py` & `smpl_3d/colab_whitebox_v4_anny.py`)**:
  - Fast post-convert any existing SMPL-X `.npz` to **NAVER ANNY v0.6 (Apache 2.0, `13,718` verts)** with `smpl_3d/colab_convert_anny.py` (`--preset fitted | idol_slim | athletic_female | athletic_male | stylized_teen`), or run the GVHMR-initialized v4 research pipeline (`smpl_3d/colab_whitebox_v4_anny.py`, math spec in [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md)).

---

## 2. Chain Clips into `>20s` Films (CLI + MCP)

Stop lighting/character drift between 5–8s generations. MotionLock extracts the pixel-exact last frame (handling Flow's audio-longer-than-video quirk), checks seam RGB MAE after each act, tracks total credit spend in a fail-closed ledger, and resumes cleanly from checkpoints.

```bash
# Copy and edit the minimal 3-act template
cp examples/story.minimal.json my_story.json

# Validate paths, durations, and credit budget first (0 credits)
python3 -m chain.cli run --manifest my_story.json --out-dir out/my_story --dry-run

# Run on Google Flow (`gflow` CLI) or your signed-in Muse Chrome CDP tab (`--backend muse`)
python3 -m chain.cli run --manifest my_story.json --backend gflow --out-dir out/my_story
```

Useful standalone utilities (no paid backend needed):
```bash
python3 -m chain.cli last-frame seg1.mp4 seg1_last.png
python3 -m chain.cli sheet seg1.mp4 seg1_sheet.png --cols 3 --rows 2
python3 -m chain.cli stitch seg1.mp4 seg2.mp4 seg3.mp4 -o final_21s.mp4
```

---

## 3. 720° Green-Screen Swap & Kinetic Title Cards

Built for commercial product & fashion clips (`tools/`):
- **Chroma-green (`#00B140`) 720° frame-bank**: Green-excess keying + luma-preserving despill keeps dark hair strands, pure white lace, and pale yellow highlights intact, and hides outfit swaps at the **180° pure-back peak-velocity frame**.
- **Anti-PPT kinetic title & fabric swatch-sweep**: Headless Chromium HTML5 Canvas 2D overlays with exact audio copy (`-c:a copy`).

```bash
# Extract a 1°-indexed transparent RGBA frame-bank from a #00B140 orbital clip
python3 tools/greenscreen_framebank.py extract \
  --input orbital_green.mp4 --outdir out/bank_01 --degrees 720

# Composite a kinetic end-card (requires: pip install playwright && playwright install chromium)
python3 tools/motion_title_card.py \
  --input ad_master.mp4 --output ad_final.mp4 \
  --preset impact-slam --headline "It's ME!" --subline "OWN THE NIGHT" --position top
```

---

## Deep Dive, Benchmarks & Legacy Tools

All engineering details, benchmarks, and earlier workflows live in [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md):
- **GVHMR + FootLock vs. NLF benchmark** (`-54.5%` foot slide, `-65.0%` pelvis jitter, true jump preservation)
- **Google Flow Omni 1.2 vs. Grok Fast benchmark** & tested prompts ([`PROMPTS.md`](PROMPTS.md))
- **Production pitfalls & guarantees** (fail-closed `budget_ledger.json`, atomic cache, `scene_geometry` + `end_frame` lock)
- **v0.1 Zero-GPU 2D HTML5 Canvas Previs** (`previs.html` + `render_previs.py`) & **v0.2 NLF TorchScript**

### Run Tests

```bash
pip install pytest
python3 -m pytest -v chain/ smpl_3d/ tools/test_showcase_kit.py
```

---

## Credits & License

- Directing discipline & trap tables distilled from [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0) (MIT, see [`skills/director-prompt-core/references/LICENSE`](skills/director-prompt-core/references/LICENSE)).
- Kinetic title easing/timing specs (`#005`, `#022`, `#024`) ported from [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt) (MIT).
- 720° green-screen frame-bank, 180° peak-velocity swap, and continuous-drift swatch curve inspired by [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190).
- World-grounded 3D capture powered at runtime on Colab by [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR); 133-keypoint 2D whole-body/hand anchors powered at runtime by [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab RTMPose (Apache-2.0); 104-bone native whitebox mesh powered at runtime by [naver/anny](https://github.com/naver/anny) (Apache-2.0).
- Royalty-free Colab AI BGM powered at runtime by [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5) (MIT).

### License Boundary
- **Repository Source Code & Skills**: [MIT License](LICENSE) (`blender_*.py` scripts are standalone MIT scripts invoked externally via the `blender --background --python` CLI; no Blender/GPL binaries or derived code are distributed here).
- **100% Commercial-Free Default Pipeline (`smpl_3d/colab_whitebox_v5_free.py`)**: Every runtime dependency, model weight, and exported `.npz` mesh is **MIT or Apache-2.0** (`NAVER Corp. ANNY` native `topology="anny"` Apache-2.0, `OpenMMLab / rtmlib RTMPose-WholeBody` Apache-2.0, `Google MediaPipe Pose Landmarker` Apache-2.0 — zero SMPL-X, MANO, or GVHMR weights touched).
- **Optional Research Legacy/Bridge Pipelines (`colab_extract_gvhmr.py` & `colab_whitebox_v4_anny.py`)**: Never bundle third-party weights. If you opt into those scripts with your own user-supplied MPI `SMPLX_*.npz` and `zju3dv/GVHMR` weights, those runs remain subject to their respective upstream non-commercial research licenses unless you hold separate commercial licenses (e.g., Meshcapade).
