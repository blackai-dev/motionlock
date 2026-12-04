# MotionLock Architecture, Benchmarks & Production Notes

This document collects the detailed engineering notes, benchmarks, and legacy (`v0.1`–`v0.2`) workflows referenced from [README.md](../README.md) and [README.zh-TW.md](../README.zh-TW.md).

---

## 1. v0.5 Commercial Showcase Kit Details (`tools/` + `skills/director-prompt-core/`)

- **Hybrid Production Routing ([skills/director-prompt-core/SKILL.md](../skills/director-prompt-core/SKILL.md))**:
  - **Complex locomotion / combat / sports** → MotionLock **3D GVHMR white-model + tail-frame chain**.
  - **Frozen/posed 360°/720° product showcase or outfit/colorway swap** → **Pure chroma-green (`#00B140`) 720° orbital frame-bank** + Canvas compositing.
  - Enforces Director's Read, Shot Table geometry, literal non-figurative direction, moderation pre-screening, and orbital anti-traps ([direction-traps.json](../skills/director-prompt-core/references/direction-traps.json): avoid negative `"no turntable"` phrasing that spawns black discs; use `"Bullet-time 720° orbital camera"` with `>=12%` sole margin; lock gaze past nose tip to prevent `"Mona Lisa"` side-eye lens tracking).
- **Chroma-Green (`#00B140`) 720° Frame-Bank & 180° Peak-Velocity Swap ([tools/greenscreen_framebank.py](../tools/greenscreen_framebank.py))**:
  - Green-excess keying (`G - max(R, B)`) + luma-preserving despill cleanly preserves fine dark hair strands, pure white lace, and pale yellow highlights while clearing `#00B140` backdrop (`alpha=0`).
  - Indexes any orbital clip into a 1°-precision transparent RGBA frame-bank (`deg_000..719.png` + `manifest.json`) with optional blink-frame interpolation, rotation-aware FFprobe, streaming decode, byte-bounded LRU cache, premultiplied shutter blur, and `swap-compose` hiding outfit swaps strictly at the **180° pure-back peak-velocity frame**.
- **Anti-PPT Kinetic Title & Swatch-Sweep Compositor ([tools/motion_title_card.py](../tools/motion_title_card.py))**:
  - Headless Chromium HTML5 Canvas 2D RGBA renderer + FFmpeg exact A/V sync (`-c:a copy`, zero desktop focus steal).
  - Presets: `mask-reveal` (`#005` + `#022`), `impact-slam` (`#024` + `#022`), `lower-third`, and `swatch-sweep` (pinked fabric swatch cards driven by a smooth **Fast → Slow Continuous Drift (never `0 px/s`) → Fast** curve with dynamic rotation, S-curve exit, and directional motion blur). Subtle alive hold-drift is enabled by default (`--no-alive-drift` to disable).

### Credits & Attribution (v0.5)
- Directing discipline & trap tables distilled from [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0) (MIT License, see [skills/director-prompt-core/references/LICENSE](../skills/director-prompt-core/references/LICENSE)).
- Kinetic title easing/timing specs (`#005`, `#022`, `#024`) ported from [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt) (MIT License).
- 720° chroma-green orbital frame-bank, positive camera phrasing, anti-side-eye gaze lock, 180° peak-velocity swap, and non-zero mid-drift swatch curve inspired by [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190).

---

## 2. v0.4 Tail-Frame Chaining Engineering & Pitfalls (`chain/`)

### Hardened Pipeline Guarantees
- **Persistent Total Budget Ledger (`budget_ledger.json`)**: Reserves `act_budget_cap` before each dispatch and retains reservations on timeout/unknown failures across retries so cumulative allowed spend never exceeds `max_total_credits`. A corrupt/unreadable ledger **fails closed**, and a per-`out_dir` lock blocks concurrent runs from double-spending.
- **Fail-Closed Cache & Legacy Guard**: Backends write to `<act_id>.tmp.mp4` and verify via `ffprobe`. The runner removes the old fingerprint before replacing the MP4, then writes new metadata hashing prompts, `scene_geometry`, `hero_ref_png`, and input files. An interruption between those steps leaves an unfingerprinted MP4 that requires `--force` to regenerate or `--adopt-legacy` to reuse.
- **Strict Upfront Pre-Flight & Cascading Dry-Run**: Blocks path traversal in `act_id` / `output_filename`, validates every act's type, duration, and files before Act 1 dispatches, and predicts downstream cascading regeneration in `--dry-run`.
- **Per-Act Seam-MAE Gate & A/V Timestamp Preservation**: Extracts the final frame via reverse-tail decode (`-sseof -0.6 -an -vf reverse -frames:v 1`), checks seam RGB MAE right after each act (for `gflow` the halt gate is **ON by default**; opt out with `--no-fail-on-seam-warning`; intentional whitebox/`initial_frame` scene cuts are not gated), preserves original `audio_start_time - video_start_time` offsets while locking per-segment A/V duration (`0.000s` drift across 5+ acts), and supports `scene_geometry` + `end_frame` scene-return lock.

### Production Pitfalls Caught & Fixed
1. **Audio outlasting video on Flow MP4s**: Google Flow containers often pad audio ~0.04s past the final video frame, causing naive `ffmpeg -sseof -0.08` extraction to return 0 frames. `chain/ffmpeg_utils.py` reverses only the final 0.6s video tail for guaranteed exact last-frame extraction.
2. **Aerial landing scene drift**: Extending an aerial leap without anchoring the landing lets the model invent unrelated scenery. Set `"end_frame"` on the final act to an Act 1 frame and re-run — checkpoint/resume skips earlier acts at zero extra cost.
3. **Celebrity/IP false positives**: Avoid naming movie titles or directors in prompts; describe original fictional characters cleanly.
4. **Known Issue — Directional Terrain (`bridge/corridor`) 90° Morph on Aerial Return**: Rotationally symmetric sets tolerate sky-leaps cleanly; directional linear terrain (a narrow bridge) can lose its axis when pulled back by `end_frame`. Declare a top-level `"scene_geometry"` lock in your manifest and inspect per-act contact sheets.

---

## 3. v0.3 GVHMR + FootLock Benchmark (`smpl_3d/`)

<div align="center">
<img src="../assets/ep12_nlf_vs_gvhmr.jpg" width="760" alt="Top: NLF vs GVHMR+FootLock White-Model | Bottom: Same Flow Omni 1.2 Flash Bamboo Output">
</div>

Apples-to-apples comparison on the same 5s martial-arts clip, same Flow prompt, and same hero reference:

| Metric | v0.2 NLF (Old) | v0.3 GVHMR + FootLock (New) | Improvement |
|---|---|---|---|
| Stance-foot horizontal slide (median) | `0.804 m/s` | `0.366 m/s` | **-54.5%** |
| Pelvis acceleration jitter (mean / p95) | `13.59 / 33.75 m/s²` | `4.75 / 10.31 m/s²` | **-65.0% / -69.5%** |
| Full-body 24-joint temporal jitter | `22.06 m/s²` | `14.49 m/s²` | **-34.3%** |
| True foot-lift / jump height | `0.000 m` (flattened) | `0.108 m` (preserved) | Auto-leveled `4.33°` floor tilt |
| Sword & final bow-stance alignment | Clips head mid-spin; lunge collapses | Zero clipping; sharp low bow-stance | Clean Omni 1.2 Flash transfer |

### Standalone CLI Usage (`smpl_3d/`)
```bash
# Run GVHMR on Colab T4/L4 (pure-PyTorch pytorch3d.transforms shim, zero C++ build)
INPUT_VIDEO=/content/input_clip.mp4 SMPLX_NEUTRAL=/content/SMPLX_NEUTRAL.npz \
  OUT_NPZ=/content/smpl_motion_gvhmr.npz python3 smpl_3d/colab_extract_gvhmr.py

# Apply ground-plane leveling + jump-preserving foot-contact lock to any MotionLock .npz
python3 smpl_3d/foot_contact_lock.py input.npz output_locked.npz --fps 24

# Render 360° low-angle FPV white-model in headless Blender 4.2 Cycles (T4 fast defaults)
SMPL_NPZ=/content/smpl_motion_gvhmr.npz OUT_DIR=/content/frames_hd \
  FAST_T4=1 RENDER_SAMPLES=12 blender -b --python smpl_3d/blender_smpl_fpv.py
```

---

## 4. Flow Omni vs. Grok Fast Benchmark (Same 3D White-Model + Hero Ref)

| Model / Cost | 360° Camera Lock | Pose & Sword Lock | Visual Texture / Bitrate | Native Audio | Best Use |
|---|---|---|---|---|---|
| **Google Flow `Omni 1.2 Flash`** (`15 cr`) | **Locks full 360° orbit** (+ pillar parallax) | **Exact start/end lunge sync** | Clean cinematic (~5–6 Mbps, slightly soft on fast motion) | Quiet (`-33` to `-40 dB`, boost in post) | **True 3D camera + multi-world reskinning** |
| **Grok Fast** (`$0 Free`) | Ignores 360° orbit (locks static frontal ref) | Improvises mid-clip choreography | **Razor-sharp 35mm film grain (~15.5 Mbps) + exact face** | Loud trailer SFX/BGM (`-21` to `-26 dB`) | High-sharpness frontal character shots |

---

## 5. Legacy Workflows (`v0.2` NLF & `v0.1` 2D Canvas Previs)

### v0.2 NLF TorchScript Pipeline (`smpl_3d/colab_extract_nlf_smpl.py`)
```bash
# 1. Pre-slice cleanly (filter black transition frames first so SMPL never collapses)
ffmpeg -i source.mp4 -vf "blackdetect=d=0.05:pix_th=0.10" -an -f null -
ffmpeg -ss 3.95 -to 9.20 -i source.mp4 -c:v libx264 -crf 18 -an input_clip.mp4

# 2. Extract 3D SMPL on Colab GPU (NeurIPS 2024 NLF TorchScript)
INPUT_VIDEO=/content/input_clip.mp4 OUT_NPZ=/content/smpl_motion.npz \
  python3 smpl_3d/colab_extract_nlf_smpl.py

# 3. Render 360° Low-Angle FPV White-Model in Blender 4.2 Cycles
SMPL_NPZ=/content/smpl_motion.npz OUT_DIR=/content/frames_hd \
  blender -b --python smpl_3d/blender_smpl_fpv.py
ffmpeg -y -framerate 24 -i /content/frames_hd/frame_%04d.png \
  -c:v libx264 -crf 17 -pix_fmt yuv420p -an smpl_360_fpv_mute.mp4
```

### v0.1 Zero-GPU 2D HTML5 Canvas Previs (`previs.html` + `render_previs.py`)

<div align="center">
<img src="../assets/demo_triple.gif" width="440" alt="Top: MotionLock 2D Previs | Mid: Google Flow Omni 1.2 (18cr) | Bottom: Grok 720p (Free)">
</div>

| Beat | 3-Way Synced Frame (`MotionLock Previs` / `Google Flow 18cr` / `Grok Free`) |
|---|---|
| **1.6s — Center Clash & Hit-Stop** | ![Clash](../assets/clash.jpg) |
| **3.0s — Aerial Somersault Cleave** | ![Aerial](../assets/aerial.jpg) |
| **5.5s — Complete Side Swap (Swords Intact)** | ![Swap](../assets/swap.jpg) |

```bash
pip install playwright && playwright install chromium
python3 render_previs.py render previs.html -o out/previs_mute.mp4 --sheet out/previs_check_12.jpg

# Build a 2-way or 3-way synced comparison MP4
python3 render_previs.py compare \
  out/previs_mute.mp4 flow_output.mp4 grok_output.mp4 \
  -l "1. MotionLock Previs (Muted)" \
  -l "2. Google Flow Omni 1.2 (18cr | Audio)" \
  -l "3. Grok 720p (Free Tier)" \
  --audio-from 1 \
  -o out/triple_compare.mp4
```

See [PROMPTS.md](../PROMPTS.md) for tested v0.1 & v0.2 prompts (including Dual-World Bamboo Forest + Moonlit Rain Courtyard templates).
