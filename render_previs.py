#!/usr/bin/env python3
"""
MotionLock — Deterministic Code-to-Video Previs & Comparator (MIT License)
==========================================================================
1. `render`: Renders a deterministic HTML5 Canvas previs (`previs.html?headless=1`)
   into a strictly muted (`-an`), 24fps H.264 MP4 matching Google Flow Omni 1.2 &
   Grok 720p native frame rates (any duration), plus a 4x3 diagnostic contact sheet.
2. `compare`: Vertically stacks 2 or 3 videos with unified `fps=24` and explicit
   `:v:0` video-stream selection (avoids FFmpeg `vstack` stalls on mismatched
   frame rates and ignores embedded `mjpeg` cover-art streams).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def require_bins(*names: str) -> None:
    for name in names:
        if not shutil.which(name):
            sys.exit(f"[ERROR] `{name}` not found on PATH.")


def find_chrome() -> str | None:
    for cand in (
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(cand).is_file():
            return cand
    return None


def probe(path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


def cmd_render(args: argparse.Namespace) -> None:
    require_bins("ffmpeg", "ffprobe")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("[ERROR] Install Playwright first: pip install playwright")

    html_path = Path(args.html).resolve()
    out_mp4 = Path(args.output).resolve()
    if not html_path.is_file():
        sys.exit(f"[ERROR] HTML file not found: {html_path}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    chrome = args.chrome or find_chrome()
    launch_kwargs: dict = {"headless": True}
    if chrome:
        launch_kwargs["executable_path"] = chrome

    from urllib.parse import urlencode
    q: dict[str, object] = {"headless": 1}
    if args.fps is not None:
        q["fps"] = args.fps
    if args.duration is not None:
        q["duration"] = args.duration
    if args.clash1 is not None:
        q["clash1"] = args.clash1
    if args.clash2 is not None:
        q["clash2"] = args.clash2
    if args.hit_stop is not None:
        q["hitStop"] = args.hit_stop
    if args.aerial_height is not None:
        q["aerialHeight"] = args.aerial_height

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(f"{html_path.as_uri()}?{urlencode(q)}", wait_until="load")
        meta = page.evaluate("window.PREVIS_META || {fps: 24, totalFrames: 144}")
        fps = int(args.fps or meta["fps"])
        total_frames = int(args.frames or meta["totalFrames"])

        ff_cmd = [
            "ffmpeg", "-y",
            "-f", "image2pipe", "-vcodec", "png", "-framerate", str(fps), "-i", "-",
            "-an",  # Strictly strip audio so synthetic noise never leaks into AI models
            "-vf", f"scale={args.width}:{args.height}:force_original_aspect_ratio=decrease,"
                   f"pad={args.width}:{args.height}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p",
            "-c:v", "libx264", "-profile:v", "high", "-level", "4.1",
            "-crf", "18", "-preset", "fast", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        for i in range(total_frames):
            page.evaluate(f"window.renderFrame({i})")
            proc.stdin.write(page.screenshot(type="png"))
        browser.close()

    proc.stdin.close()
    stderr_out = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"[ERROR] ffmpeg failed:\n{stderr_out.decode('utf-8', errors='ignore')}")

    info = probe(out_mp4)
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if audio_streams:
        sys.exit(f"[ERROR] Unexpected audio stream found in {out_mp4}!")
    dur = float(info.get("format", {}).get("duration", 0.0))
    print(f"[OK] Rendered muted previs: {out_mp4} ({args.width}x{args.height} @ {fps}fps, {dur:.2f}s, audio_streams=0)")

    if args.sheet:
        sheet_path = Path(args.sheet).resolve()
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        interval = max(dur / 12.0, 0.08)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(out_mp4),
                "-vf", f"fps=1/{interval:.4f},scale=480:270:force_original_aspect_ratio=decrease,"
                       f"pad=480:270:(ow-iw)/2:(oh-ih)/2:black,tile=4x3:padding=6:margin=6:color=0x141418",
                "-frames:v", "1", "-q:v", "2", str(sheet_path),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"[OK] 12-frame diagnostic sheet: {sheet_path}")


def cmd_compare(args: argparse.Namespace) -> None:
    require_bins("ffmpeg")
    inputs = [Path(p).resolve() for p in args.videos]
    if not (2 <= len(inputs) <= 3):
        sys.exit("[ERROR] Provide 2 or 3 videos to compare.")
    for p in inputs:
        if not p.is_file():
            sys.exit(f"[ERROR] Video not found: {p}")

    labels = args.labels or [p.stem for p in inputs]
    if len(labels) != len(inputs):
        sys.exit("[ERROR] Number of --label flags must match number of videos.")

    out_mp4 = Path(args.output).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    panel_w = args.panel_width
    panel_h = args.panel_height
    div = 4
    chains = []
    tags = []

    for idx, label in enumerate(labels):
        safe_label = label.replace(":", "\\:").replace("'", "\\'")
        tag = f"p{idx}"
        tags.append(f"[{tag}]")
        pad_tail = f",pad={panel_w}:{panel_h + div}:0:0:color=black" if idx < len(inputs) - 1 else ""
        # Explicit `:v:0` skips embedded cover-art streams (e.g. Grok mjpeg stream 0:v:1);
        # Unified `fps=` prevents FFmpeg vstack stalls across 25fps vs 24fps sources!
        chains.append(
            f"[{idx}:v:0]scale={panel_w}:{panel_h}:force_original_aspect_ratio=increase,"
            f"crop={panel_w}:{panel_h},fps={args.fps},"
            f"drawbox=x=0:y=0:w={panel_w}:h=38:color=black@0.62:t=fill,"
            f"drawtext=text='{safe_label}':expansion=none:x=14:y=10:fontsize=20:fontcolor=white"
            f"{pad_tail}[{tag}]"
        )

    chains.append(f"{''.join(tags)}vstack=inputs={len(inputs)}:shortest=1[v]")
    ff_cmd = ["ffmpeg", "-y"]
    for p in inputs:
        ff_cmd += ["-i", str(p)]
    ff_cmd += [
        "-filter_complex", ";".join(chains),
        "-map", "[v]",
        "-map", f"{args.audio_from}:a:0?",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-crf", "21", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ]
    subprocess.run(ff_cmd, check=True)
    print(f"[OK] Stacked comparison video: {out_mp4}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MotionLock: Deterministic Code-to-Video Motion Previs for Google Flow & Grok.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="Render HTML5 Canvas previs to muted 24fps MP4 (+ diagnostic sheet)")
    r.add_argument("html", nargs="?", default="previs.html", help="Path to previs HTML file")
    r.add_argument("-o", "--output", default="out/previs_mute.mp4", help="Output muted MP4 path")
    r.add_argument("--sheet", default="out/previs_check_12.jpg", help="Output 4x3 diagnostic sheet path")
    r.add_argument("--width", type=int, default=1280)
    r.add_argument("--height", type=int, default=720)
    r.add_argument("--fps", type=int, default=None, help="Override FPS (default: read from previs.html, 24)")
    r.add_argument("--duration", type=float, default=None, help="Override clip duration in seconds (4–15)")
    r.add_argument("--clash1", type=int, default=None, help="Override Clash 1 hit-stop frame")
    r.add_argument("--clash2", type=int, default=None, help="Override Clash 2 aerial parry frame")
    r.add_argument("--hit-stop", type=int, default=None, help="Override hit-stop freeze frames (1–8)")
    r.add_argument("--aerial-height", type=int, default=None, help="Override aerial jump peak height in px")
    r.add_argument("--frames", type=int, default=None, help="Override total frame count")
    r.add_argument("--chrome", default=None, help="Explicit Chrome/Chromium binary path")
    r.set_defaults(func=cmd_render)

    c = sub.add_parser("compare", help="Stack 2-3 videos vertically with unified 24fps and labels")
    c.add_argument("videos", nargs="+", help="2 or 3 input MP4 files (e.g., previs.mp4 flow.mp4 grok.mp4)")
    c.add_argument("-l", "--label", dest="labels", action="append", help="Label per video (repeat in order)")
    c.add_argument("-o", "--output", default="out/compare_stacked.mp4", help="Output comparison MP4")
    c.add_argument("--fps", type=int, default=24, help="Unified output FPS (default: 24)")
    c.add_argument("--audio-from", type=int, default=1, help="0-based input index to take audio from (default: 1)")
    c.add_argument("--panel-width", type=int, default=960)
    c.add_argument("--panel-height", type=int, default=450)
    c.set_defaults(func=cmd_compare)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
