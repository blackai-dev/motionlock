#!/usr/bin/env python3
"""
MotionLock v0.4 — Cross-Platform CLI (macOS / Linux, MIT)

Examples:
  python3 -m chain.cli last-frame seg1.mp4 seg1_last.png
  python3 -m chain.cli sheet seg1.mp4 seg1_sheet.png --cols 3 --rows 2
  python3 -m chain.cli compare src.mp4 white_model.mp4 -o compare.mp4 --layout hstack
  python3 -m chain.cli cuts fight_clip.mp4 --threshold 0.35 --sheet cuts.png
  python3 -m chain.cli stitch seg1.mp4 seg2.mp4 seg3.mp4 -o final_21s.mp4
  python3 -m chain.cli run --manifest story.json --backend gflow --out-dir out/story
  python3 -m chain.cli mcp-config
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ffmpeg_utils import (
    compare_stack,
    detect_scene_cuts,
    extract_last_frame,
    make_contact_sheet,
    probe_video,
    stitch_chain,
)
from .runner import run_story_chain


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="motionlock-chain",
        description="MotionLock v0.4 — Local-FFmpeg Tail-Frame Video Chaining CLI (Muse & Google Flow)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Inspect video resolution, fps, frames, duration, and audio.")
    p_probe.add_argument("video", help="Input video file")

    p_lf = sub.add_parser("last-frame", help="Extract pixel-exact final frame PNG for I2V chaining.")
    p_lf.add_argument("video", help="Input video file")
    p_lf.add_argument("out_png", help="Output PNG path")

    p_sh = sub.add_parser("sheet", help="Render an evenly spaced cols x rows QA contact sheet PNG.")
    p_sh.add_argument("video", help="Input video file")
    p_sh.add_argument("out_png", help="Output PNG path")
    p_sh.add_argument("--cols", type=int, default=3)
    p_sh.add_argument("--rows", type=int, default=2)
    p_sh.add_argument("--tile-width", type=int, default=480)

    p_cmp = sub.add_parser("compare", help="Stack two videos side-by-side (hstack) or top/bottom (vstack) for QA.")
    p_cmp.add_argument("video_a", help="Left / top video (e.g. source reference)")
    p_cmp.add_argument("video_b", help="Right / bottom video (e.g. white-model)")
    p_cmp.add_argument("-o", "--output", required=True, help="Output stacked MP4 path")
    p_cmp.add_argument("--layout", choices=["hstack", "vstack"], default="hstack", help="Stack orientation (default: hstack)")
    p_cmp.add_argument("--width", type=int, default=None, help="Optional per-panel width (even pixels)")
    p_cmp.add_argument("--height", type=int, default=None, help="Optional per-panel height (even pixels)")
    p_cmp.add_argument("--fps", type=float, default=None, help="Optional output FPS (defaults to video_a FPS)")
    p_cmp.add_argument("--audio", choices=["a", "b", "none"], default="a", help="Which input provides audio (default: a)")

    p_cuts = sub.add_parser("cuts", help="Detect scene cut timestamps & shot timeline (plus optional midpoint sheet).")
    p_cuts.add_argument("video", help="Input video file")
    p_cuts.add_argument("--threshold", type=float, default=0.35, help="FFmpeg scene score threshold 0..1 (default: 0.35)")
    p_cuts.add_argument("--min-gap", type=float, default=0.2, help="Minimum seconds between cuts (default: 0.2)")
    p_cuts.add_argument("--sheet", default=None, help="Optional output PNG showing 1 midpoint frame per shot")
    p_cuts.add_argument("--cols", type=int, default=4, help="Columns for optional shot contact sheet")
    p_cuts.add_argument("--tile-width", type=int, default=360, help="Tile width for optional shot contact sheet")

    p_st = sub.add_parser("stitch", help="Seamlessly concatenate chained segments (drop join dup frame + xfade + loudnorm).")
    p_st.add_argument("segments", nargs="+", help="Ordered segment MP4 paths")
    p_st.add_argument("-o", "--output", required=True, help="Output MP4 path")
    p_st.add_argument("--fps", type=int, default=24)
    p_st.add_argument("--width", type=int, default=1280)
    p_st.add_argument("--height", type=int, default=720)
    p_st.add_argument("--keep-dup-frame", action="store_true", help="Do not drop frame 0 on segments 2..N")
    p_st.add_argument("--xfade", type=float, default=0.08, help="Audio crossfade seconds (default: 0.08)")
    p_st.add_argument("--no-loudnorm", action="store_true", help="Disable -16 LUFS loudness normalization")

    p_run = sub.add_parser("run", help="Run a multi-act story manifest end-to-end.")
    p_run.add_argument("--manifest", required=True, help="Path to story JSON manifest")
    p_run.add_argument("--out-dir", required=True, help="Output directory for acts, sheets, and final MP4")
    p_run.add_argument("--backend", choices=["gflow", "muse"], default=None, help="Override manifest backend")
    p_run.add_argument("--force", action="store_true", help="Re-generate acts even if segment MP4 already exists")
    p_run.add_argument("--adopt-legacy", action="store_true", help="Adopt existing unfingerprinted legacy MP4s into .meta.json instead of halting")
    p_run.add_argument("--fail-on-seam-warning", action="store_true", help="Halt before dispatching the next act if a tail-continuation seam exceeds the MAE threshold (default ON for gflow)")
    p_run.add_argument("--no-fail-on-seam-warning", action="store_true", help="Opt out of the seam halt gate (seam warnings are only reported)")
    p_run.add_argument("--dry-run", action="store_true", help="Validate manifest & print planned steps without calling backends")

    sub.add_parser("mcp-config", help="Print ready-to-paste MCP server JSON config for Claude Code / Cursor / Antigravity.")

    args = ap.parse_args(argv)

    if args.cmd == "probe":
        print(json.dumps(probe_video(args.video), indent=2))
        return 0

    if args.cmd == "last-frame":
        out = extract_last_frame(args.video, args.out_png)
        print(json.dumps({"last_frame_png": out}, indent=2))
        return 0

    if args.cmd == "sheet":
        out = make_contact_sheet(args.video, args.out_png, cols=args.cols, rows=args.rows, tile_width=args.tile_width)
        print(json.dumps({"sheet_png": out}, indent=2))
        return 0

    if args.cmd == "compare":
        meta = compare_stack(
            args.video_a,
            args.video_b,
            args.output,
            layout=args.layout,
            width=args.width,
            height=args.height,
            fps=args.fps,
            audio_from=args.audio,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "cuts":
        res = detect_scene_cuts(
            args.video,
            threshold=args.threshold,
            min_gap_sec=args.min_gap,
            out_sheet_png=args.sheet,
            cols=args.cols,
            tile_width=args.tile_width,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "stitch":
        meta = stitch_chain(
            args.segments,
            args.output,
            fps=args.fps,
            width=args.width,
            height=args.height,
            drop_join_duplicate=False if args.keep_dup_frame else "auto",
            audio_xfade_sec=args.xfade,
            loudnorm=not args.no_loudnorm,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "run":
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        res = run_story_chain(
            manifest,
            args.out_dir,
            backend_name=args.backend,
            force=args.force,
            dry_run=args.dry_run,
            adopt_legacy=args.adopt_legacy,
            fail_on_seam_warning=True if args.fail_on_seam_warning else (False if args.no_fail_on_seam_warning else None),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "mcp-config":
        repo_root = str(Path(__file__).resolve().parent.parent)
        cfg = {
            "mcpServers": {
                "motionlock-chain": {
                    "command": sys.executable,
                    "args": ["-m", "chain.mcp_server"],
                    "cwd": repo_root,
                }
            }
        }
        print(json.dumps(cfg, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
