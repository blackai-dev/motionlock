<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock

**Make studio-grade 3D white-models for free on Google Colab — ready for Google Flow, HappyWan & Seedance.**

*Zero local GPU · 3 clicks in Colab (no coding) · Ready-to-paste prompts · MIT License*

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
      <sub><b>1. [Experimental Preview · single person · GEM-X] Make your own 3D white-model for free</b><br>Neutral matte gray · native 3/4 camera · true 3D (GEM-X / SOMA, single person)<br>8.7s clip, 736×1280 @ 24fps · multi-person &amp; stable default: ANNY v4 (cobalt via <code>MANNEQUIN_COLOR</code>)</sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/ep11_dual_world.gif" width="360" alt="3D White-Model to AI Video"><br>
      <sub><b>2. Drop into Google Flow / HappyWan / Seedance</b><br>Exact same dance & motion → any character, outfit & world</sub>
    </td>
  </tr>
</table>

</div>

---

## Why Make Your Own White-Model Here?

- **100% Free on Google Colab**: Stop buying paid white-model packs. Turn *any* dance or action clip into your own clean 3D motion reference — no local GPU required.
- **Built for AI Video Models (Flow / HappyWan / Seedance)**:
  - **Faceless smooth egg-head** → AI won't leak the original person's face or hairstyle.
  - **Neutral matte-gray body + seamless gray background** (cobalt / crimson tints remain available via `MANNEQUIN_COLOR`) → AI locks onto body motion cleanly instead of hallucinating floor tiles.
  - **Smooth camera follow** → dancer stays dead-center even when walking across frame (choose **3/4 Portrait** or **Full-Body**).
- **See Real Video Results First**: Watch a 15-second side-by-side comparison (**Google Flow vs. HappyWan**, real motion fidelity & dollar cost) on [**@vincentjuan0507's X post**](https://x.com/vincentjuan0507/status/2131199792034332893).

<p align="center">
  <img src="assets/pro_mannequin_old_vs_new.jpg" width="880" alt="Old White-Model vs New Pro White-Model"><br>
  <sub><b>Left (old)</b>: visible face + floor grid + dancer drifts off to the left · <b>Right (new)</b>: faceless egg-head + seamless sweep + stays centered the whole time</sub>
</p>

---

## How to Use (3 Clicks, Zero Coding)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)

1. Click **Open In Colab** → switch **Runtime → Change runtime type → T4 GPU** *(free tier works; L4 / A100 is faster)*.
2. Click **Play** on **Step 1** (boot GPU) and **Step 2** (upload your `.mp4` clip + free `SMPLX_NEUTRAL.npz` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/)).
3. Click **Play** on **Step 3** and choose **1 Style Preset**:
   - **Reels / Dance Face-Swap** *(3/4 portrait, matte color body, faceless egg-head, smooth follow — best for Flow / HappyWan)*
   - **Full-Body Studio** *(full body + floor contact shadows, smooth follow)*
   - **Match Original Camera** *(1:1 original framing)*
   - **Classic Clay + Floor Grid**

Colab shows a 6-frame preview, **auto-downloads your white-model MP4**, and prints a **ready-to-paste prompt** for Google Flow / HappyWan / Seedance.

> **Change style without waiting**: Want both 3/4 and Full-Body from the same video? Just pick another preset and click Play — 3D motion is cached so it skips straight to rendering.

---

## How It Works

```mermaid
flowchart LR
    A["Your Video (.mp4)"] --> B["Stage 1: Extract 3D Motion
    (Free Colab GPU · Run Once)"]
    B --> C["Reusable 3D File (.npz)"]
    C --> D["Stage 2: Studio Render
    (Pick Style & Camera Anytime)"]
    D --> E["Pro White-Model (.mp4)"]
    E --> F["Stage 3: Google Flow /
    HappyWan / Seedance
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

- **Experimental single-person World-space path (`smpl_3d/gemx/`, NVlabs GEM-X + SOMA-X)**: true 3D motion rendered with a native Blender 3/4 camera on a neutral matte-gray mesh (demo above: single clip, single seed, visual check only = *conditional GO*). Multi-person stays on the ANNY v4 path. Upstream weights (GEM-X / SAM 3D Body / DINOv3, NVIDIA Open Model License + SAM License + DINOv3 License) are downloaded by the user at runtime and never bundled; the default GEM-X detector `yolox_humanart.onnx` is **not** used (Human-Art is non-commercial) — use Megvii `yolox_x` COCO instead. Commercial status is **not cleared**: see [`docs/GEMX_LICENSE_AUDIT.md`](docs/GEMX_LICENSE_AUDIT.md) and [`.audit/backbone-licenses.tsv`](.audit/backbone-licenses.tsv).
  - **Run (T4 ≈ 2.5–5 min per 12–15 s clip)**: `python smpl_3d/gemx/gemx_single_runner.py --video clip.mp4 --gemx-root GEM-X --detector-onnx yolox_x_coco.onnx --out geom.npz` (FP16 kp2d + Pose with automatic FP32 fallback, GEM-X clock locked at 30 Hz; background-camera failure falls back to static camera and sets `qa_flags`) → `python smpl_3d/gemx/gemx_to_blender_npz.py --geom geom.npz --out blender.npz` (defaults: yaw **+35°** within [-45,+45], focal **50 mm**, resampled to **24 fps** on the 17k+5 grid) → `smpl_3d/gemx/blender_studio_gemx_single.py` (neutral matte-gray, 3/4 camera).
  - **Known limits**: fast full-body spins (up to ~73° spine-lean outliers) and moving-camera clips miss the QA gate (mean d2 ≈ 13 mm vs ≤ 11.5); a clean mid-motion clip passes. Multi-person: use ANNY v4.
- **Agent Skills (`skills/`)**: [`motionlock-colab-whitebox`](skills/motionlock-colab-whitebox/SKILL.md) · [`director-prompt-core`](skills/director-prompt-core/SKILL.md) (incl. [5-block restyle template](skills/director-prompt-core/references/whitemodel-restyle-template.md)) · [`motionlock-chain`](skills/motionlock-chain/SKILL.md) (`>20s` tail-frame chaining) · [`acestep-colab-bgm`](skills/acestep-colab-bgm/SKILL.md) (free Colab AI BGM).
- **Batch Colab CLI**: [`smpl_3d/scripts/run_colab_v4.sh`](smpl_3d/scripts/run_colab_v4.sh) (supports `CAM_MODE`, `STUDIO_CAM_FOLLOW`, `MANNEQUIN_COLOR` incl. comma-separated multi-color e.g. `cobalt,crimson`, `FACELESS_EGG_HEAD`, `FLOOR_MODE`, `BODYKUN_JOINTS`, `MAX_PERSONS` default `1` / `2..4` for shared-world multi-person with auto contrasting colors `cobalt → crimson → emerald → amber`, `MIN_TRACK_RATIO`) · QA CLI: `python3 -m chain.cli compare` & `cuts`.
- **Full Technical Specs & Extra Scripts**: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md) · [`PROMPTS.md`](PROMPTS.md).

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
- Royalty-free Colab AI BGM powered at runtime by [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5) (MIT).
- Extra post-production tooling (`tools/`) inspired by [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt) (MIT) and [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190).

### License Boundary
- **Experimental GEM-X / SOMA-X single-person path**: code Apache-2.0; weights are user-downloaded NVIDIA Open Model License + Meta SAM License + DINOv3 License; **commercial-use status not cleared** (open items in `docs/GEMX_LICENSE_AUDIT.md`). Never bundled here: this repo ships code only; anyone who downloads the GEM-X / SOMA-X weights must follow the upstream OML + SAM + DINOv3 terms (indemnity, revocable, trade-control, redistribution-with-license).
- **Repository Source Code & Skills**: [MIT License](LICENSE) (`blender_*.py` scripts are standalone MIT scripts invoked externally via the `blender --background --python` CLI; no Blender/GPL binaries or derived code are distributed here).
- **Exported v4 ANNY `.npz` Mesh Assets**: **Apache-2.0** (`NAVER Corp. ANNY`, `rig="anny", topology="anny"`, `13,718` vertices / `27,420` triangles — zero SMPL-X or MANO topology, vertices, or pose/shape parameters are exported).
- **User-Supplied Upstream Weights (`GVHMR` & `MPI SMPL-X`)**: Never bundled or redistributed in this repository. Runtime extraction/bridge stages that load user-supplied MPI `SMPLX_*.npz` and `zju3dv/GVHMR` weights remain subject to their respective upstream non-commercial research licenses unless you hold separate commercial licenses from the upstream rightsholders (e.g., Meshcapade).
