<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock

**Deterministic 2D/3D motion-anchoring & `>20–60s` local-FFmpeg tail-frame video chaining toolkit (CLI + Stdio MCP + Agent Skill) for Google Flow (`Omni 1.2`), Muse, and Grok — macOS / Linux, pure MIT.**

Supported platforms are macOS and Linux. Windows is not supported.

[繁體中文說明](README.zh-TW.md) · [Prompt Templates](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![v0.5 Commercial Showcase Kit](https://img.shields.io/badge/v0.5-Commercial_Showcase_Kit-ea580c?style=flat-square)](#v05-commercial-showcase-kit-director-skill--720-green-screen-bank--kinetic-end-cards)
[![v0.4 21s+ Chain + MCP](https://img.shields.io/badge/v0.4-21s+_Tail--Frame_Chain_+_MCP-7c3aed?style=flat-square)](#v04-cross-platform-tail-frame-chaining-cli--stdio-mcp--skill-2060s-films)
[![v0.3 GVHMR + FootLock](https://img.shields.io/badge/v0.3-GVHMR_+_FootLock-059669?style=flat-square)](#v03-world-grounded-gvhmr--foot-contact-lock-mac--linux--free-colab)
[![v0.2 3D SMPL](https://img.shields.io/badge/v0.2-3D_SMPL_+_Blender_360°-dc2626?style=flat-square)](#v02-real-video--3d-smpl--360-fpv-orbit)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#flow-omni-vs-grok-fast-benchmark)

<br>

<img src="assets/v04_dual_21s_chain.jpg" width="760" alt="Top: Google Flow Omni 1.2 21.25s Snow-Maple Ice Sword | Bottom: Muse 20.9s Volcanic Flame-Lightning">

*v0.4: Anchor Act 1 (`0–5.3s`) with GVHMR + FootLock 3D white-model choreography → chain Act 2..N (`>21s`) via local FFmpeg tail-frame anchoring + seam-MAE verification on **Google Flow** or **Muse** — cross-platform MIT (`macOS / Linux`).*

</div>

---

## v0.5: Commercial Showcase Kit (Director Skill + 720° Green-Screen Bank + Kinetic End-Cards)

**MotionLock v0.5** expands beyond martial-arts choreography into a full-stack commercial & product showcase toolkit (`tools/` + `skills/director-prompt-core/`):

- **Hybrid Production Routing (`skills/director-prompt-core/SKILL.md`)**:
  - **Complex locomotion / combat / sports** → MotionLock v0.3/v0.4 **3D GVHMR white-model + tail-frame chain**.
  - **Frozen/posed 360°/720° product showcase or outfit/colorway swap** → **Pure chroma-green (`#00B140`) 720° orbital frame-bank** + Canvas compositing.
  - Enforces Director's Read, Shot Table geometry, literal non-figurative direction, moderation pre-screening, and orbital anti-traps (`references/direction-traps.json`: ban negative `"no turntable"` wording that spawns black discs; enforce `"Bullet-time 720° orbital camera"` with `>=12%` sole margin; lock gaze past nose tip to prevent `"Mona Lisa"` side-eye lens tracking).
- **Chroma-Green (`#00B140`) 720° Orbital Frame-Bank & 180° Peak-Velocity Swap (`tools/greenscreen_framebank.py`)**:
  - Uses green-excess keying (`G - max(R, B)`) + luma-preserving despill — cleanly preserves fine dark hair strands, pure white lace, **and** pale yellow highlights while eliminating `#00B140` backdrop (`alpha=0`).
  - Indexes any orbital clip into a 1°-precision transparent RGBA frame-bank (`deg_000..719.png` + `manifest.json`) with optional blink-frame interpolation, plus `swap-compose` for hiding outfit/colorway swaps strictly at the **180° pure-back peak-velocity motion-blur frame**.
- **Anti-PPT Kinetic Title & Swatch-Sweep Compositor (`tools/motion_title_card.py`)**:
  - Headless Chromium HTML5 Canvas 2D RGBA renderer + FFmpeg exact A/V sync (`-c:a copy`, zero desktop focus steal).
  - Presets: `mask-reveal` (`#005` + `#022`), `impact-slam` (`#024` + `#022`), `lower-third`, and `swatch-sweep` (pinked fabric swatch cards driven by a smooth **Fast → Slow Continuous Drift (never `0 px/s`) → Fast** curve with dynamic rotation, S-curve exit, and directional motion blur). Subtle alive hold-drift is enabled by default across title presets (`--no-alive-drift` to disable).

### Quick Start (v0.5)

```bash
# 1. Verify chroma-green hair/white/yellow/sole keyer self-test
python3 tools/greenscreen_framebank.py self-test --outdir out/gs_qa

# 2. Extract a 1°-indexed 720° transparent RGBA frame-bank from a #00B140 orbital clip
python3 tools/greenscreen_framebank.py extract \
  --input orbital_green.mp4 --outdir out/bank_01 --degrees 720

# 3. Composite kinetic end-card or flying fabric swatch-sweep onto any MP4
python3 tools/motion_title_card.py \
  --input ad_master.mp4 --output ad_final.mp4 \
  --preset impact-slam --headline "It's ME!" --subline "OWN THE NIGHT" --position top

# 4. Run v0.5 unit & FFmpeg integration tests
python3 -m pytest -v tools/test_showcase_kit.py
```

### Credits & Attribution (v0.5)
- Directing discipline & trap tables distilled from [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0) (MIT License, see `skills/director-prompt-core/references/LICENSE`).
- Kinetic title easing/timing specs (`#005`, `#022`, `#024`) ported from [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt) (MIT License).
- 720° chroma-green orbital frame-bank, anti-turntable positive camera phrasing, anti-side-eye gaze lock, 180° peak-velocity swap, and non-zero mid-drift swatch curve inspired by [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190)'s public AI workflow breakdown.

---

## v0.4: Cross-Platform Tail-Frame Chaining CLI + Stdio MCP + Skill (`>20–60s` Films)

Plain text-based "extend video" prompts often drift in lighting (night → day) or character identity across segments. **MotionLock v0.4 (`chain/`)** pairs **v0.3 3D white-model anchoring** with deterministic **local `ffmpeg` tail-frame extraction, seam-MAE verification, and resumable multi-act orchestration** across **macOS and Linux**:

- **Dual Backends**:
  - `--backend gflow` — Official `gflow` CLI (`video edit` for Act 1 3D white-model lock → `video i2v --initial-frame` / `--end-frame` for Act 2..N), automatically wrapped in `xvfb-run` on Linux so headed browsers never steal desktop focus.
  - `--backend muse` — Connects cleanly to the user's own already-signed-in `https://muse.ai/` Chrome CDP tab (no Windows-only Electron app required, zero credentials stored).
- **Hardened Engineering Pipeline**:
  - **Persistent Total Budget Ledger (`budget_ledger.json`)**: Reserves `act_budget_cap` before each dispatch and retains reservations on timeout/unknown failures across retries so cumulative allowed spend never exceeds `max_total_credits`. A corrupt/unreadable ledger **fails closed** (the run refuses to start instead of resetting spent budget to 0), and a per-`out_dir` lock blocks concurrent runs from double-spending it.
  - **Fail-Closed Cache & Legacy Guard**: Backends write to `<act_id>.tmp.mp4` and verify it via `ffprobe`. The runner removes the old fingerprint before replacing the MP4, then writes new metadata that hashes prompts, `scene_geometry`, `hero_ref_png`, and input files. An interruption between those steps leaves an unfingerprinted MP4 that requires `--force` to regenerate or `--adopt-legacy` to reuse without verifying its inputs. Metadata from older versions cannot detect pre-existing video and fingerprint mismatches.
  - **Strict Upfront Pre-Flight & Cascading Dry-Run**: Blocks path traversal in `act_id` / `output_filename`, validates every act's type, duration, and files before Act 1 dispatches, and predicts downstream cascading regeneration in `--dry-run`. Every real run first executes the same no-spend preflight over **all** acts (legacy-MP4 guard, cascade, worst-case budget, `initial_frame`) so failures surface before the first paid call.
  - **Per-Act Seam-MAE Gate & A/V Timestamp Preservation**: Extracts the final frame via reverse-tail decode, checks seam RGB MAE right after each act (for gflow the halt gate is **ON by default**; opt out with `--no-fail-on-seam-warning`. Only tail-continuation acts are gated — an intentional whitebox/`initial_frame` scene cut is not), preserves original `audio_start_time - video_start_time` offsets while locking per-segment A/V duration (`0.000s` drift across 5+ acts), and supports `scene_geometry` global prompt lock + `end_frame` scene-return lock.
- **Three Entrypoints**:
  1. **CLI**: `python3 -m chain.cli {probe,last-frame,sheet,stitch,run,mcp-config}`
  2. **Zero-Dep Stdio MCP Server**: `python3 -m chain.mcp_server` (pure Python 3.10+ stdlib JSON-RPC 2.0, works in Antigravity / Claude Code / Cursor)
  3. **Agent Skill**: [skills/motionlock-chain/SKILL.md](skills/motionlock-chain/SKILL.md)

### Production Pitfalls Caught & Fixed in v0.4
1. **Audio outlasting video on Flow MP4s**: Google Flow containers often pad audio ~0.04s past the final video frame, causing naive `ffmpeg -sseof -0.08` extraction to return 0 frames. `chain/ffmpeg_utils.py` reverses only the final 0.6s video tail (`-an -vf reverse -frames:v 1`) for guaranteed exact last-frame extraction.
2. **Aerial landing scene drift**: Extending an aerial leap without anchoring the landing lets the model invent unrelated scenery (extra pavilions/lanterns). Set `"end_frame"` on the final act to an Act 1 bridge frame and re-run — checkpoint/resume skips Acts 1–2 at zero extra cost and lands pixel-for-pixel back on the original set.
3. **Celebrity/IP false positives on reference images**: Avoid naming movie titles or directors in image/video prompts; describe original fictional characters cleanly so Flow's third-party IP guard never rejects your input frames.
4. **Known Issue — Directional Terrain (`bridge/corridor`) 90° Morph on Aerial Return**: Rotationally symmetric sets (circular altars, open plazas) tolerate sky-leaps cleanly; directional linear terrain (a narrow bridge) can lose its axis once sky-only frames drop ground landmarks, causing a mid-landing 90° morph when pulled back by `end_frame`. Mitigate by declaring a top-level `"scene_geometry"` lock in your manifest (e.g., `"Wide stone bridge running strictly LEFT-TO-RIGHT parallel to the camera"`) so every act inherits the exact camera-to-axis orientation, and always visually inspect per-act contact sheets.

### Quick Start (v0.4)

```bash
# Run a 3-act >21s story manifest end-to-end (supports --dry-run and automatic resume)
python3 -m chain.cli run --manifest story.json --backend gflow --out-dir out/story

# Print ready-to-paste MCP server config for Claude Code / Cursor / Antigravity
python3 -m chain.cli mcp-config

# Run the full unit, failure-path (budget/timeout/partial-file/cache), FFmpeg, CLI & live stdio MCP test suite
# (Inside an activated virtual environment, install pytest first if not already installed)
python3 -m pip install pytest
python3 -m pytest -v chain/
```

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

### One-Click Free Colab + Antigravity CLI (`agy`) White-Model Factory

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)

Google Colab runtimes (including the free T4 tier) now include built-in **Antigravity CLI (`agy`)** running directly on the same GPU container as your notebook:
1. Click **Open In Colab** above (`colab/MotionLock_Whitebox_Agy.ipynb`) and switch **Runtime → Change runtime type → T4 GPU**.
2. Run **Cell 1** to mount Google Drive, clone this repo, and install [`skills/motionlock-colab-whitebox/SKILL.md`](skills/motionlock-colab-whitebox/SKILL.md) into `~/.gemini/config/skills/` (and `~/.gemini/skills/`).
3. Open **Antigravity CLI** (`Ctrl+Shift+P` / `Cmd+Shift+P` → **Antigravity CLI**, or type `agy` in the Colab terminal) and invoke `/motionlock-colab-whitebox` with your clip path + `SMPLX_NEUTRAL.npz` on Drive — `agy` handles black-frame cleanup, GVHMR + FootLock extraction, 3-keyframe visual QA, headless Blender 4.2 Cycles rendering, and saving the final whitebox MP4 + contact sheet back to Google Drive. (A direct one-cell non-`agy` fallback is also included in Cell 3.)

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
