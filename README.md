<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock

**Deterministic HTML5 Canvas choreography engine to lock motion, timing, and props in Google Flow (`Omni 1.2`) and Grok 720p — configurable duration (4s–15s), zero paid API keys, pure MIT.**

[繁體中文說明](README.zh-TW.md) · [Prompt Templates](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#why-motionlock)
[![Grok 720p](https://img.shields.io/badge/Grok_720p-Free_Tier-111827?style=flat-square)](#why-motionlock)
[![Output](https://img.shields.io/badge/Previs-24fps_Muted_MP4-d97706?style=flat-square)](#quick-start)

<br>

<img src="assets/demo_triple.gif" width="460" alt="Top: MotionLock Previs | Mid: Google Flow Omni 1.2 (18cr) | Bottom: Grok 720p (Free)">

*Top: Deterministic muted HTML5 Canvas previs (`0 credits` to iterate). Middle: Google Flow `Omni 1.2` (`18 credits`). Bottom: Grok 720p (`Free tier`, vanishing-sword bug cured).*

</div>

---

## Why MotionLock?

When generating complex martial-arts or action shots from a single keyframe + text prompt:
- **Grok 720p (Free tier)** delivers strong kinetic energy and locks 3D CG style, **but frequently drops weapons mid-fight and truncates requested durations** (e.g., 10s → 8s).
- **Google Flow (`Omni 1.2`)** keeps props intact across multi-cut shots, **but longer single takes drift into floaty motion and close-ups shift toward live-action faces**.

**MotionLock** lets you define exact blocking, hit-stop frames, aerial trajectories, and side swaps in clean HTML5 Canvas code (`previs.html`), preview/scrub live in any browser at **0 credit cost**, and export a strictly muted 24fps reference MP4 (`previs_mute.mp4`) for Google Flow (`Omni 1.2` Ingredients) or Grok (Free tier):

1. **Zero-credit iteration**: tweak `CONFIG` (`durationSec`, `fps`, `clash1Frame`, `hitStopFrames`, `aerialHeightPx`) and scrub frame-by-frame in Chrome/Safari.
2. **Google Flow (`Omni 1.2`, 18 credits / 6s demo)**: locks stylized 3D CG art style, hits exact clash timing, executes the aerial overhead cleave and complete left/right side swap with both swords intact.
3. **Grok 720p (Free tier, $0)**: literally executes the full 360° upside-down aerial somersault + side swap, outputs exact duration, and **cures the vanishing-sword bug**.

## Side-by-Side Verification (6s Wuxia Demo — Same Previs + Same Keyframe)

| Beat | 3-Way Synced Frame (`MotionLock Previs` / `Google Flow 18cr` / `Grok Free`) |
|---|---|
| **1.6s — Center Clash & Hit-Stop** | ![Clash](assets/clash.jpg) |
| **3.0s — Aerial Somersault Cleave** | ![Aerial](assets/aerial.jpg) |
| **5.5s — Complete Side Swap (Swords Intact)** | ![Swap](assets/swap.jpg) |

## Quick Start

### 1. Edit Moves Without Hand-Coding JavaScript
`render_previs.py` only renders the HTML scene to a muted MP4 — you don't need to hand-code Canvas animation keyframes yourself:

- **Quick timing tweaks (no code editing)**: Open `previs.html` in any browser to play, scrub, and tune `Duration`, `Clash 1/2`, `Hit-Stop`, and `Aerial Height` live in the parameter bar, then click **Copy CLI Command** to render with those exact parameters.
- **Change choreography or build a brand-new scene (with an AI Coding Agent)**: Tell **Antigravity, Claude Code, Codex, or Cursor** what you want in plain language:

  > Edit `previs.html` (keep `window.PREVIS_META` and `window.renderFrame(frameIdx)` intact, zero grid lines/stick figures/HUD when `?headless=1`): make it 8 seconds at 24fps; at 2.0s fighter A performs a low sweeping kick while fighter B backflips over it; at 4.5s both clash mid-air with a 4-frame hit-stop; finish with a slow camera pull-back. Then run `python3 render_previs.py render previs.html`.

Iterate for **0 credits** in your browser until the timing looks right, then spend credits once in Flow or Grok.

### 2. Render Muted 24fps Previs MP4 + 12-Frame Check Sheet
Requires Python 3.9+, `ffmpeg`, `ffprobe`, and `playwright` (automatically detects system Chrome/Chromium):

```bash
pip install playwright
python3 render_previs.py render previs.html -o out/previs_mute.mp4 --sheet out/previs_check_12.jpg
```

Inspect `out/previs_check_12.jpg` to confirm zero wireframes, grid lines, or HUD bars, then upload `out/previs_mute.mp4` + your style keyframe to Google Flow or Grok using [PROMPTS.md](PROMPTS.md).

### 3. Build a 2-Way or 3-Way Synced Comparison MP4
`render_previs.py compare` unifies `fps=24` and maps `:v:0` explicitly so FFmpeg `vstack` never stalls on mismatched frame rates or chokes on Grok's embedded `mjpeg` cover-art stream:

```bash
python3 render_previs.py compare \
  out/previs_mute.mp4 flow_output.mp4 grok_output.mp4 \
  -l "1. MotionLock Previs (Muted)" \
  -l "2. Google Flow Omni 1.2 (18cr | Audio)" \
  -l "3. Grok 720p (Free Tier)" \
  --audio-from 1 \
  -o out/triple_compare.mp4
```

## License

[MIT](LICENSE)
