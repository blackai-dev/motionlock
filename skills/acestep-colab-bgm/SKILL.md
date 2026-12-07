---
name: acestep-colab-bgm
description: Generate commercial-grade, royalty-free AI BGM music (exact duration, BPM, key, style) on a free Google Colab T4 GPU using open-source ACE-Step 1.5 (MIT), download 48kHz WAV tracks, and losslessly mux onto any MP4 video with -14 LUFS loudness normalization and guaranteed Colab VM teardown. Use when the user asks to generate AI BGM, score/dub a silent MP4 video, or create custom-BPM/duration instrumental tracks without paid music APIs.
---

# ACE-Step 1.5 Colab BGM Skill

Generate high-quality, exact-duration AI BGM on a **free Google Colab T4 GPU** (zero local GPU required, zero paid music APIs, ~7 seconds per 32s track after model download) and losslessly mux it onto target MP4 footage.

## Prerequisites
- `colab` CLI authenticated (`google-colab-cli`), driven through the bundled `scripts/colab_safe_run.sh` wrapper (guarantees VM teardown on exit/error/Ctrl+C; override path via `COLAB_SAFE_RUN` or `--colab-safe-run`).
- Local `ffmpeg` and `ffprobe` on `PATH` for lossless video muxing (`-c:v copy`).

## One-Command Usage

Run the bundled CLI script to generate 1 or more takes on Colab T4 and automatically mux onto a target video:

```bash
python3 skills/acestep-colab-bgm/scripts/generate_bgm.py \
  --caption "Modern K-pop girl group dance practice instrumental, punchy club hip-hop pop groove, crisp tight kick and snappy clap, bouncy 808 sub bass glide, sharp syncopated metallic synth pluck hook, clean studio mix, no vocals, instrumental only" \
  --bpm 135 \
  --key "F# minor" \
  --duration 32 \
  --takes 2 \
  --out-dir /path/to/output_dir \
  --prefix my_bgm \
  --video /path/to/silent_video.mp4
```

### Key Arguments
| Flag | Default | Purpose |
|---|---|---|
| `--caption` | *(required)* | Style, genre, instruments, mood, production traits (end with `no vocals, instrumental only` for BGM) |
| `--lyrics` | `[Intro]\n[Verse]\n[Pre-Chorus]\n[Drop]\n[Chorus]\n[Outro]` | Structural section tags (or real lyrics if `--vocal` is passed) |
| `--vocal` | `false` | Omit for pure instrumental BGM; pass `--vocal` to allow singing |
| `--bpm` | `120` | Exact tempo (match video choreography/cut rhythm) |
| `--key` | `""` | Musical key (e.g., `"F# minor"`, `"C minor"`, `"D major"`) |
| `--duration` | Auto from `--video`, else `30.0` | Exact track length in seconds (`10`–`600`) |
| `--takes` | `2` | Number of distinct seed variations generated in one Colab session |
| `--seeds` | Auto (`42000+bpm`, ...) | Optional comma-separated explicit seeds (e.g., `42135,88135`) |
| `--gpu` | `T4` | `T4` (free tier, auto-patches float32) or `L4` (native bf16) |
| `--video` | *(optional)* | Target MP4; muxes each WAV with `-c:v copy` + `-14 LUFS` loudnorm + clean fade-in/out |
| `--out-dir` | `.` | Local directory for `.wav` and muxed `.mp4` outputs |
| `--prefix` | `acestep` | Filename prefix (`<prefix>_take1.wav`, `<video_stem>_<prefix>_take1.mp4`) |
| `--colab-safe-run` | Bundled `scripts/colab_safe_run.sh` (or `$COLAB_SAFE_RUN`) | Path to safe Colab runner script |
| `--timeout` | `600` | Colab idle timeout in seconds |

## Production Rules & Battle-Tested Workarounds (Do Not Skip)

1. **T4 Pre-Ampere `float16` NaN Bug (CRITICAL)**:
   - Upstream `ACE-Step-1.5` (`acestep/core/generation/handler/init_service_orchestrator.py`) hardcodes `self.dtype = torch.float16` on pre-Ampere GPUs (Tesla T4) and ignores `ACESTEP_DTYPE=float32`, causing all-NaN latents.
   - `generate_bgm.py` automatically patches `self.dtype = torch.float16` -> `self.dtype = torch.float32` on T4 before initializing the DiT.
2. **T4 Host RAM Limit (12.7 GB) — Skip 1.7B LM Planner**:
   - Loading `acestep-5Hz-lm-1.7B` alongside `float32` DiT on T4 triggers kernel OOM.
   - On `T4`, `generate_bgm.py` runs **DiT-only (`thinking=False`)** with explicit `caption`, `bpm`, `keyscale`, `duration`, and structural section tags (`[Intro]`, `[Verse]`, `[Drop]`, `[Chorus]`, `[Outro]`). Peak VRAM is ~11.96 GB / 14.6 GB and generation takes **~6–8s per 32s track**.
   - On `L4` (24 GB VRAM / 53 GB RAM, native `bfloat16`), you may optionally enable `--enable-lm`.
3. **Colab Python 3.13 Compatibility**:
   - Do **not** run `pip install -e .` on Colab Python 3.13 (`pyproject.toml` caps `<3.13`). Install only missing lightweight deps and add `/content/ACE-Step-1.5` to `sys.path` to keep Colab's preinstalled CUDA PyTorch intact.
4. **Always Guarantee VM Teardown**:
   - Always execute through the bundled `scripts/colab_safe_run.sh` so `trap cleanup EXIT INT TERM` stops the Colab session even on failure.
5. **Lossless Video Muxing Standard**:
   - Always preserve the original video stream bit-for-bit (`-c:v copy`), encode audio to `aac -ar 48000 -b:a 192k`, trim to exact video duration, apply `afade=t=in:st=0:d=0.05` + `afade=t=out` (1.0s tail), and normalize loudness to `loudnorm=I=-14:TP=-1.5:LRA=11`.
   - Never overwrite the original silent MP4; save alongside it with a descriptive suffix.

## Workflow Checklist
1. Probe target video duration/fps with `ffprobe` (or let `--video` auto-detect duration).
2. Decide BPM, key, genre, instruments, and structural arc matching the edit.
3. Run `generate_bgm.py` with `--takes 2` so the user gets 2 distinct takes in a single Colab session (~2 min total including checkpoint download).
4. Verify output `.wav` and muxed `.mp4` durations, codecs, and sample rate (`48000 Hz`) with `ffprobe`, and confirm zero leftover Colab sessions.
