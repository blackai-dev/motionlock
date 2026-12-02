---
name: motionlock-chain
description: Cross-platform (macOS/Linux) local-FFmpeg tail-frame video chaining engine for MotionLock v0.4. Anchor Act 1 with 3D GVHMR white-model choreography, then chain >20s seamless multi-act short films on Google Flow (gflow CLI) or Muse (Chrome CDP) with pixel-locked last-frame I2V, automatic contact-sheet QA, and duplicate-frame-free stitching.
---

# MotionLock Chain (`v0.4`)

Build >20–60s coherent, zero-drift AI short films across **macOS and Linux** using standard local `ffmpeg` + either **Google Flow (`gflow` CLI >= 0.111.0)** or **Muse (`https://muse.ai/` via user's own signed-in Chrome CDP)**. Windows is not supported.

## Why Local FFmpeg Tail-Frame Locking Works

Plain text-based "extend video" prompts often drift in lighting (night → day) or character identity across segments. MotionLock v0.4 fixes this deterministically:
1. **Act 1 Physical Anchor**: Lock body proportions, weapon alignment, and 360° camera geometry using a MotionLock `smpl_3d/` GVHMR + FootLock white-model MP4 (Google Flow `video edit`) or 6-beat storyboard PNG (Muse).
2. **Local Tail-Frame Anchoring + `scene_geometry`**: Extract the final video frame (`last_frame.png`) locally via reverse-tail decode (`-sseof -0.6 -an -vf reverse`) and pass it as `first_frame` for Act 2..N. For directional linear terrain (bridges, corridors, streets) that leaves the ground during aerial shots, set top-level `"scene_geometry"` in the manifest (declaring camera-to-axis orientation) + `"end_frame"` on the landing act to prevent mid-landing 90° terrain morphs.
3. **Transactional Safety & Per-Act QA**:
   - Persistent `budget_ledger.json` reserves credit caps before each dispatch and retains unknown-charge reservations across retries so total spend stays within `max_total_credits`. A corrupt ledger fails closed; concurrent runs on one `out_dir` are locked out. Every real run does a no-spend preflight over all acts first.
   - Outputs write to `<act_id>.tmp.mp4` and pass `ffprobe`. The old fingerprint is removed before the MP4 is replaced, and new metadata is written afterward. An interruption between those steps leaves an unfingerprinted MP4 that requires `--force` to regenerate or `--adopt-legacy` to reuse without verifying its inputs. Metadata from older versions cannot detect pre-existing video and fingerprint mismatches.
   - Seam halt gate is ON by default for gflow (opt out: `--no-fail-on-seam-warning`; MCP omits the arg to defer to the manifest). It halts immediately before spending credits on Act `k+1` if Act `k`'s seam RGB MAE exceeds threshold.
4. **A/V-Synced Local Stitch**: Under `auto`, drops duplicate frame 0 ONLY when seam MAE ≤ 18, preserves original `audio_start_time - video_start_time` offsets while locking per-segment A/V duration (`0.000s` cumulative drift), and normalizes loudness to `-16 LUFS`.

## Prerequisites

- Python 3.10+ and `ffmpeg` / `ffprobe` on `PATH`
- For **Google Flow**: `gflow >= 0.111.0` signed in (`xvfb-run` auto-used on Linux to prevent desktop popups)
- For **Muse**: `playwright` installed + user's own Chrome running with remote debugging (`--remote-debugging-port=19825`) and an open signed-in `https://muse.ai/` tab (no credentials stored)

## CLI Commands

```bash
# 1. Extract pixel-exact tail frame for next I2V act
python3 -m chain.cli last-frame out/act1.mp4 out/act1_lastframe.png

# 2. Generate 3x2 visual QA contact sheet
python3 -m chain.cli sheet out/act1.mp4 out/act1_sheet.png --cols 3 --rows 2

# 3. Run full multi-act story manifest (supports resume; add --dry-run to validate)
python3 -m chain.cli run --manifest story.json --backend gflow --out-dir out/story

# 4. Seamlessly stitch segments locally
python3 -m chain.cli stitch out/act1.mp4 out/act2.mp4 out/act3.mp4 -o out/final_21s.mp4

# 5. Print ready-to-paste MCP server JSON config (Antigravity / Claude Code / Cursor)
python3 -m chain.cli mcp-config
```

## MCP Server (`chain.mcp_server`)

Zero external MCP dependencies (pure Python 3.10+ stdlib JSON-RPC 2.0 over stdio):

```json
{
  "mcpServers": {
    "motionlock-chain": {
      "command": "python3",
      "args": ["-m", "chain.mcp_server"],
      "cwd": "/path/to/motionlock"
    }
  }
}
```

Exposed MCP tools:
- `motionlock_probe_video`
- `motionlock_extract_last_frame`
- `motionlock_make_contact_sheet`
- `motionlock_stitch_chain`
- `motionlock_generate_segment`
- `motionlock_run_story_chain`
