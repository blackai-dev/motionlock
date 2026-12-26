> [!IMPORTANT]
> **New Flagship Successor -> [`blackai-dev/orbit-mannequin`](https://github.com/blackai-dev/orbit-mannequin)**
> Looking for the zero-SMPL 3D camera-free mannequin pipeline (`0° -> +145°` orbit, free Colab T4, verified drag-and-drop ComfyUI MiniMax H3 & RelayVSR x2 UI workflows, and installable AI Agent Skill)? Head to **`orbit-mannequin`**. This repo stays archived here so existing ANNY v4 links keep working.

<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock

**Make studio-grade 3D white-models on Google Colab — ready for MiniMax H3, Google Flow, HappyWan & Seedance.**

*MIT code · Stable multi-person 3-click Colab (ANNY v4) · Experimental zero-SMPL single-person CLI (GEM-X / SOMA-X) · Ready-to-paste prompts*

[繁體中文](README.zh-TW.md) · [**▶ Open 3-Click Colab Studio**](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) · [**🎬 Watch Real Flow vs. HappyWan Results on X**](https://x.com/vincentjuan0507/status/2131199792034332893)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)
[![Watch Demo on X](https://img.shields.io/badge/Watch%20Demo%20on%20X-Flow%20vs%20HappyWan-000000?style=flat-square&logo=x)](https://x.com/vincentjuan0507/status/2131199792034332893)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Tests](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml)

<br>

<table>
  <tr>
    <td align="center" width="46%">
      <img src="assets/gemx_3q_faced_gray_preview.gif" width="230" alt="GEM-X SOMA single-person neutral matte-gray white-model, native Blender 3/4 camera"><br>
      <sub><b>1. Experimental Preview: GEM-X / SOMA-X (single-person CLI)</b><br>Neutral matte-gray mesh · native Blender 3/4 camera (+35°, 50 mm) · 24 fps · zero SMPL<br>8.7 s clip, 736×1280. For multi-person and the 3-click Colab, use the stable ANNY v4 path below.</sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/ep11_dual_world.gif" width="360" alt="3D White-Model to AI Video"><br>
      <sub><b>2. Drop into MiniMax H3 / Google Flow / HappyWan / Seedance</b><br>Exact same dance & motion → any character, outfit & world</sub>
    </td>
  </tr>
</table>

</div>

---

## Why Make Your Own White-Model Here?

- **Free Colab T4, no paid packs**: Stop buying white-model packs. Turn your own dance or action clips into clean 3D motion references with no local GPU. Upstream model licences still apply, see [License Boundary](#license-boundary).
- **Built for AI Video Models (MiniMax H3 / Flow / HappyWan / Seedance)**:
  - **Faceless smooth egg-head** *(ANNY v4)* → AI won't leak the original person's face or hairstyle.
  - **Neutral matte-gray body + seamless gray background** → AI locks onto body motion cleanly instead of hallucinating floor tiles. *(ANNY v4 also offers cobalt / crimson tints via `MANNEQUIN_COLOR`.)*
  - **Smooth camera follow** *(ANNY v4)* → dancer stays dead-center even when walking across frame (choose **3/4 Portrait** or **Full-Body**). The experimental GEM-X path uses a fixed native 3/4 camera.
- **See Real Video Results First**: Watch a 15-second side-by-side comparison (**Google Flow vs. HappyWan**, real motion fidelity & dollar cost, made with the stable ANNY v4 path) on [**@vincentjuan0507's X post**](https://x.com/vincentjuan0507/status/2131199792034332893).

<p align="center">
  <img src="assets/pro_mannequin_old_vs_new.jpg" width="880" alt="Old White-Model vs New Pro White-Model"><br>
  <sub><b>ANNY v4 · Left (old)</b>: visible face + floor grid + dancer drifts off to the left · <b>Right (new)</b>: faceless egg-head + seamless sweep + stays centered the whole time</sub>
</p>

---

## How to Use: Stable Multi-Person Path (ANNY v4 · 3 Clicks in Colab)

> This notebook runs the stable **ANNY v4 + GVHMR** pipeline and needs a user-supplied MPI `SMPLX_NEUTRAL.npz`. The experimental zero-SMPL **GEM-X** single-person CLI is described in [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)

1. Click **Open In Colab** → switch **Runtime → Change runtime type → T4 GPU** *(free tier works; L4 / A100 is faster)*.
2. Click **Play** on **Step 1** (boot GPU) and **Step 2** (upload your `.mp4` clip + free `SMPLX_NEUTRAL.npz` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/)).
3. Click **Play** on **Step 3** and choose **1 Style Preset**:
   - **MiniMax H3 / Seedance 2.5 (3/4 Neutral Gray · 24fps + 17k+5)** *(default — neutral matte-gray body for single or multi-person, native `736×1280` @ `24 fps` snapped to H3's `17k+5` frame grid)*
   - **MiniMax H3 / Seedance 2.5 (Full-Body Neutral Gray · 24fps + 17k+5)** *(same H3 24 fps neutral-gray recipe in full-body framing)*
   - **Reels / Dance Face-Swap** *(3/4 portrait, 30 fps matte cobalt body, faceless egg-head, smooth follow — best for Flow / HappyWan)*
   - **Full-Body Studio** *(full body + floor contact shadows, smooth follow)*
   - **Match Original Camera** *(1:1 original framing)*
   - **Classic Clay + Floor Grid**

Colab shows a 6-frame preview, **auto-downloads your white-model MP4**, and prints a **ready-to-paste prompt** tailored to either **MiniMax H3** (`<Video 1>` structured format) or **Google Flow / HappyWan / Seedance**.

> **Change style without waiting**: Want both MiniMax H3 24 fps neutral-gray and Flow 30 fps cobalt from the same video? Just pick another preset and click Play — Stage 1 3D motion is cached so it skips straight to resampling and rendering.

---

## How It Works

*Diagram: the stable ANNY v4 3-click Colab flow. The experimental GEM-X path runs from the CLI (`gemx_single_runner.py` → `gemx_to_blender_npz.py` → `blender_studio_gemx_single.py`).*

```mermaid
flowchart LR
    A["Your Video (.mp4)"] --> B["Stage 1: Extract 3D Motion
    (Free Colab GPU · Run Once)"]
    B --> C["Reusable 3D File (.npz)"]
    C --> D["Stage 2: Studio Render
    (24fps H3 Gray or 30fps Flow)"]
    D --> E["Pro White-Model (.mp4)"]
    E --> F["Stage 3: MiniMax H3 /
    Google Flow / HappyWan / Seedance
    (+ Character & Scene Photo)"]
```

---

<details>
<summary><b>For Developers & AI Agents (CLI, MCP, Advanced Flags, Multi-Act Chaining & Tests)</b></summary>

### Run via AI Coding Agent (Claude Code / Cursor / Antigravity)
```bash
git clone https://github.com/blackai-dev/motionlock.git
cd motionlock
pip install -r requirements.txt
python3 -m chain.cli mcp-config
```

- **Experimental single-person path (`smpl_3d/gemx/`, NVlabs GEM-X + SOMA-X)**: true 3D motion rendered with a native Blender 3/4 camera on a neutral matte-gray mesh, no SMPL / SMPL-X / MANO loaded. CLI only (no Colab notebook yet). Details, defaults and measured results: [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md) (includes a controlled MiniMax H3 comparison against ANNY v4: one clip, one seed, visual check). Upstream weights are downloaded by the user at runtime and never bundled. **Commercial use is not cleared**: see [`docs/GEMX_LICENSE_AUDIT.md`](docs/GEMX_LICENSE_AUDIT.md).
  - **Run (T4 ≈ 2.5–5 min per 12–15 s clip; defaults yaw +35°, 50 mm, 24 fps)**: `python smpl_3d/gemx/gemx_single_runner.py --video clip.mp4 --gemx-root GEM-X --detector-onnx yolox_x_coco.onnx --out geom.npz` → `python smpl_3d/gemx/gemx_to_blender_npz.py --geom geom.npz --out blender.npz` → `smpl_3d/gemx/blender_studio_gemx_single.py` (neutral matte-gray, 3/4 camera). Use Megvii `yolox_x` COCO as the detector; the GEM-X default `yolox_humanart.onnx` is non-commercial and must not be used.
  - **Known limits**: tested on 3 clips, 1 passed our strict motion checks. Works best on static-camera, moderate-motion single-person clips. Fast full-body spins and moving-camera shots currently show posture errors and jitter. For multi-person or moving cameras, use ANNY v4. Numbers: [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md).
- **Agent Skills (`skills/`)**: [`motionlock-colab-whitebox`](skills/motionlock-colab-whitebox/SKILL.md) · [`director-prompt-core`](skills/director-prompt-core/SKILL.md) (incl. [5-block restyle template](skills/director-prompt-core/references/whitemodel-restyle-template.md)) · [`motionlock-chain`](skills/motionlock-chain/SKILL.md) (`>20s` tail-frame chaining) · [`acestep-colab-bgm`](skills/acestep-colab-bgm/SKILL.md) (free Colab AI BGM).
- **Batch Colab CLI**: [`smpl_3d/scripts/run_colab_v4.sh`](smpl_3d/scripts/run_colab_v4.sh) (supports `CAM_MODE`, `STUDIO_CAM_FOLLOW`, `MANNEQUIN_COLOR` incl. comma-separated multi-color e.g. `cobalt,crimson`, `FACELESS_EGG_HEAD`, `FLOOR_MODE`, `BODYKUN_JOINTS`, `MAX_PERSONS` default `1` / `2..4` for shared-world multi-person with auto contrasting colors `cobalt → crimson → emerald → amber`, `MIN_TRACK_RATIO`) · QA CLI: `python3 -m chain.cli compare` & `cuts`.
- **Full Technical Specs & Extra Scripts**: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md) · [`docs/GRAYBOX_EVAL_PROCEDURE.md`](docs/GRAYBOX_EVAL_PROCEDURE.md) · [`PROMPTS.md`](PROMPTS.md).

### Run Tests
```bash
pip install pytest
python3 -m pytest -v chain/ smpl_3d/test_motionlock_v03.py smpl_3d/test_anny_backend.py smpl_3d/test_whitebox_v4.py smpl_3d/test_blender_studio_anny.py smpl_3d/test_multi_person.py smpl_3d/gemx/test_gemx_license_guard.py smpl_3d/gemx/test_gemx_defaults.py tools/test_showcase_kit.py
```

</details>

---

## Credits & License

- Directing discipline & trap tables distilled from [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0) (MIT, see [`skills/director-prompt-core/references/LICENSE`](skills/director-prompt-core/references/LICENSE)).
- World-grounded 3D capture powered at runtime on Colab by [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR); 2D whole-body/hand anchors powered at runtime by [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab RTMPose (Apache-2.0); 104-bone native whitebox mesh powered at runtime by [naver/anny](https://github.com/naver/anny) (Apache-2.0).
- Experimental single-person 3D capture powered at runtime by [NVlabs/GEM-X](https://github.com/NVlabs/GEM-X) and [NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X) (Apache-2.0 code with per-file exceptions; weights under NVIDIA Open Model License, built on Meta SAM 3D Body and DINOv3), with Megvii [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) `yolox_x` COCO detector (Apache-2.0).
- Royalty-free Colab AI BGM powered at runtime by [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5) (MIT).
- Extra post-production tooling (`tools/`) inspired by [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt) (MIT) and [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190).

### License Boundary
- **Repository Source Code & Skills**: [MIT License](LICENSE) (`blender_*.py` scripts are standalone MIT scripts invoked externally via the `blender --background --python` CLI; no Blender/GPL binaries or derived code are distributed here).
- **Experimental GEM-X / SOMA-X single-person path**: this repo's wrapper code is MIT; upstream GEM-X / SOMA-X code is Apache-2.0 with per-file exceptions. Upstream weights (NVIDIA Open Model License + Meta SAM License + DINOv3 License) are downloaded by the user at runtime and never bundled; follow the upstream terms. **Commercial-use status is not cleared** (open items in [`docs/GEMX_LICENSE_AUDIT.md`](docs/GEMX_LICENSE_AUDIT.md)). Zero SMPL / SMPL-X / MANO or Human-Art weights are loaded.
- **Exported v4 ANNY `.npz` Mesh Assets**: **Apache-2.0** (`NAVER Corp. ANNY`, `rig="anny", topology="anny"`, `13,718` vertices / `27,420` triangles — zero SMPL-X or MANO topology, vertices, or pose/shape parameters are exported).
- **User-Supplied Upstream Weights (`GVHMR` & `MPI SMPL-X`)**: Never bundled or redistributed in this repository. Runtime extraction/bridge stages that load user-supplied MPI `SMPLX_*.npz` and `zju3dv/GVHMR` weights remain subject to their respective upstream non-commercial research licenses unless you hold separate commercial licenses from the upstream rightsholders (e.g., Meshcapade).
