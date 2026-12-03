#!/usr/bin/env python3
"""
greenscreen_framebank.py — Chroma-Green (#00B140) 720° Orbital Frame-Bank & 180° Peak-Velocity Swap Tool.

Implements the hybrid showcase pipeline:
1. Extract clean RGBA frames from pure chroma-green (#00B140) 720° bullet-time videos
   using green-excess chroma keying (G - max(R, B)), preserving fine black hair,
   pure white highlights, AND pale yellow accents with zero white/green halo.
2. Index frames by exact angle (deg_000.png .. deg_719.png, 1° precision) with
   optional blink-frame interpolation and 0°/180°/360°/540° phase manifest.
3. Compose multi-bank whip-spin videos where swaps happen strictly on the 180°
   pure-back frame at peak angular velocity (with shutter motion blur).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = data["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": fps,
        "duration": float(data["format"]["duration"]),
    }


def read_video_rgb_frames(path: Path, width: int, height: int) -> list[np.ndarray]:
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(path),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape((n, height, width, 3))
    return [arr[i].copy() for i in range(n)]


def chroma_key_despill_rgba(
    rgb_u8: np.ndarray,
    *,
    key_low: float = 0.055,
    key_high: float = 0.21,
    despill_strength: float = 0.92,
    edge_gamma: float = 1.0,
) -> np.ndarray:
    """
    Green-excess chroma key + luma-preserving green spill suppression.

    Why `G - max(R, B)` works for white AND pale yellow clothing:
    - Pure chroma green (#00B140): R=0.00, G=0.69, B=0.25 -> G - max(R,B) = 0.44 (keyed out!)
    - Pale yellow (#F6E27F):       R=0.96, G=0.89, B=0.50 -> G - max(R,B) = -0.07 (100% kept!)
    - Pure white (#FFFFFF):        R=1.00, G=1.00, B=1.00 -> G - max(R,B) = 0.00 (100% kept!)
    - Fine dark hair over green:   intermediate G excess  -> smooth anti-aliased alpha!
    """
    rgb = rgb_u8.astype(np.float32) / 255.0
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    max_rb = np.maximum(r, b)
    g_excess = g - max_rb

    # Smooth alpha matte (1 = foreground, 0 = pure green screen)
    denom = max(1e-5, key_high - key_low)
    matte = 1.0 - np.clip((g_excess - key_low) / denom, 0.0, 1.0)
    if edge_gamma != 1.0:
        matte = np.power(matte, edge_gamma)

    # Suppress green spill on foreground and semi-transparent hair edges
    spill = np.maximum(0.0, g - max_rb)
    g_clean = g - spill * despill_strength
    # Gentle neutral luma compensation on edge spill to prevent magenta/dark fringing
    luma_restore = spill * despill_strength * 0.22
    r_clean = np.clip(r + luma_restore * 0.55, 0.0, 1.0)
    b_clean = np.clip(b + luma_restore * 0.45, 0.0, 1.0)

    # Zero out RGB where fully transparent to avoid halo on bilinear resize
    visible = (matte > 0.004).astype(np.float32)
    out = np.zeros((rgb_u8.shape[0], rgb_u8.shape[1], 4), dtype=np.uint8)
    out[..., 0] = np.clip(r_clean * visible * 255.0, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(g_clean * visible * 255.0, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(b_clean * visible * 255.0, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(matte * 255.0, 0, 255).astype(np.uint8)
    return out


def interpolate_dropped_frames(frames: list[np.ndarray], drop_indices: set[int]) -> list[np.ndarray]:
    if not drop_indices:
        return frames
    n = len(frames)
    out = list(frames)
    for idx in sorted(drop_indices):
        if idx < 0 or idx >= n:
            continue
        prev_i = idx - 1
        while prev_i >= 0 and prev_i in drop_indices:
            prev_i -= 1
        next_i = idx + 1
        while next_i < n and next_i in drop_indices:
            next_i += 1
        if prev_i >= 0 and next_i < n:
            w = (idx - prev_i) / float(next_i - prev_i)
            blended = (
                frames[prev_i].astype(np.float32) * (1.0 - w)
                + frames[next_i].astype(np.float32) * w
            )
            out[idx] = np.clip(blended, 0, 255).astype(np.uint8)
        elif prev_i >= 0:
            out[idx] = frames[prev_i].copy()
        elif next_i < n:
            out[idx] = frames[next_i].copy()
    return out


def extract_bank(
    input_video: Path,
    out_dir: Path,
    *,
    degrees: int = 720,
    start_frame: int = 0,
    end_frame: int | None = None,
    front_offset_deg: float = 0.0,
    drop_frames: set[int] | None = None,
    key_low: float = 0.055,
    key_high: float = 0.21,
    despill: float = 0.92,
    save_all_degrees: bool = True,
) -> dict:
    meta = probe_video(input_video)
    frames = read_video_rgb_frames(input_video, meta["width"], meta["height"])
    if not frames:
        raise RuntimeError(f"No frames decoded from {input_video}")

    if drop_frames:
        frames = interpolate_dropped_frames(frames, drop_frames)

    sf = max(0, start_frame)
    ef = len(frames) - 1 if end_frame is None else min(len(frames) - 1, end_frame)
    usable = frames[sf : ef + 1]
    if len(usable) < 2:
        raise RuntimeError("Need at least 2 usable frames to build an orbital frame-bank.")

    out_dir.mkdir(parents=True, exist_ok=True)
    rgba_frames = [
        chroma_key_despill_rgba(f, key_low=key_low, key_high=key_high, despill_strength=despill)
        for f in usable
    ]

    # Map each target integer degree [0..degrees-1] to nearest (or blended) source frame
    n_src = len(rgba_frames)
    saved_count = 0
    deg_to_src: dict[str, int] = {}

    if save_all_degrees:
        for deg in range(degrees):
            shifted = (deg + front_offset_deg) % degrees
            src_pos = (shifted / float(degrees)) * (n_src - 1)
            src_idx = int(round(src_pos))
            deg_to_src[str(deg)] = src_idx
            Image.fromarray(rgba_frames[src_idx], mode="RGBA").save(
                out_dir / f"deg_{deg:03d}.png", compress_level=3
            )
            saved_count += 1
    else:
        for idx, rgba in enumerate(rgba_frames):
            deg = int(round((idx / float(n_src - 1)) * (degrees - 1)))
            deg_to_src[str(deg)] = idx
            Image.fromarray(rgba, mode="RGBA").save(
                out_dir / f"src_{idx:04d}_deg_{deg:03d}.png", compress_level=3
            )
            saved_count += 1

    manifest = {
        "source_video": str(input_video.resolve()),
        "width": meta["width"],
        "height": meta["height"],
        "fps": meta["fps"],
        "source_frames_used": n_src,
        "degrees": degrees,
        "front_offset_deg": front_offset_deg,
        "key_low": key_low,
        "key_high": key_high,
        "despill": despill,
        "phase_anchors": {
            "front_0": 0,
            "back_swap_180": 180 % degrees,
            "front_hero_360": 360 % degrees,
            "back_swap_540": 540 % degrees,
        },
        "saved_pngs": saved_count,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def angle_curve_720_whip(t_norm: float) -> tuple[float, float]:
    """
    Smooth C-infinity whip-spin angle curve over 1 beat (t_norm in [0, 1]):
    - Peaks angular velocity cleanly at 180° (t ≈ 0.20) and 540° (t ≈ 0.80) for invisible back-side swaps
    - Slows smoothly around 360° (t = 0.50, hero front display) WITHOUT ever dropping to 0°/s!
    Returns (angle_deg_in_0_720, normalized_velocity_0_to_1).
    """
    # Base linear ramp + two smooth harmonic slowdowns at 0°/360°/720° -> peak speed at 180° and 540°
    # d(theta)/dt = 720 * (1 - 0.62 * cos(4*pi*t))  -> min at t=0, 0.5, 1.0 (never 0!), max at t=0.25, 0.75 (180°, 540°)
    amp = 0.62
    theta = 720.0 * (t_norm - (amp / (4.0 * math.pi)) * math.sin(4.0 * math.pi * t_norm))
    vel = 1.0 - amp * math.cos(4.0 * math.pi * t_norm)  # range [0.38, 1.62]
    vel_norm = max(0.0, min(1.0, (vel - (1.0 - amp)) / (2.0 * amp)))
    return theta % 720.0, vel_norm


def compose_swap_reel(
    bank_dirs: list[Path],
    output_mp4: Path,
    *,
    fps: int = 30,
    beat_sec: float = 2.22,
    bg_hex: str = "#1A1216",
) -> dict:
    """
    Compose N 720° frame-banks into a beat-synced whip-spin video where
    every bank transition happens strictly at 180° pure-back peak velocity
    with directional shutter motion blur.
    """
    if len(bank_dirs) < 1:
        raise ValueError("Need at least one frame-bank directory.")

    manifests = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in bank_dirs]
    w, h = manifests[0]["width"], manifests[0]["height"]
    for m in manifests[1:]:
        if m["width"] != w or m["height"] != h:
            raise ValueError(f"Mismatched bank dimensions: expected {w}x{h}, got {m['width']}x{m['height']}")
    bg_hex_clean = bg_hex.lstrip("#")
    if len(bg_hex_clean) != 6 or any(c not in "0123456789abcdefABCDEF" for c in bg_hex_clean):
        raise ValueError(f"Invalid hex color: {bg_hex!r} (expected #RRGGBB)")
    bg_rgb = tuple(int(bg_hex_clean[i : i + 2], 16) for i in (0, 2, 4))

    total_beats = len(bank_dirs)
    total_frames = max(1, int(round(total_beats * beat_sec * fps)))

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    cache: dict[tuple[int, int], np.ndarray] = {}

    def load_deg(bank_idx: int, deg: int) -> np.ndarray:
        n_deg = int(manifests[bank_idx].get("degrees", 720))
        deg_mapped = int(round((deg % 720.0) / 720.0 * n_deg)) % n_deg
        key = (bank_idx, deg_mapped)
        if key not in cache:
            p = bank_dirs[bank_idx] / f"deg_{deg_mapped:03d}.png"
            cache[key] = np.array(Image.open(p).convert("RGBA"), dtype=np.float32)
            if len(cache) > 120:
                cache.pop(next(iter(cache)))
        return cache[key]

    bg_canvas = np.zeros((h, w, 3), dtype=np.float32)
    bg_canvas[..., 0] = bg_rgb[0]
    bg_canvas[..., 1] = bg_rgb[1]
    bg_canvas[..., 2] = bg_rgb[2]

    try:
        for fi in range(total_frames):
            t = fi / float(fps)
            beat_f = t / beat_sec
            beat_idx = min(total_beats - 1, int(beat_f))
            t_norm = min(0.9999, beat_f - beat_idx)
            deg, vel_norm = angle_curve_720_whip(t_norm)

            # Swap strictly at 180° pure-back (t_norm >= 0.25 transitions into current beat's bank)
            active_bank = beat_idx if (deg >= 180.0 or beat_idx == 0) else (beat_idx - 1)

            # Shutter motion blur proportional to angular velocity (blend 3 adjacent degree samples)
            if vel_norm > 0.55:
                spread = int(round(4 + 10 * vel_norm))
                rgba = (
                    0.25 * load_deg(active_bank, int(deg - spread))
                    + 0.50 * load_deg(active_bank, int(deg))
                    + 0.25 * load_deg(active_bank, int(deg + spread))
                )
            else:
                rgba = load_deg(active_bank, int(deg))

            alpha = rgba[..., 3:4] / 255.0
            comp = rgba[..., :3] * alpha + bg_canvas * (1.0 - alpha)
            proc.stdin.write(np.clip(comp, 0, 255).astype(np.uint8).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg compose failed with code {rc}")
    return {
        "ok": True,
        "output": str(output_mp4.resolve()),
        "banks": len(bank_dirs),
        "frames": total_frames,
        "fps": fps,
        "duration_sec": round(total_frames / float(fps), 3),
    }


def run_self_test(out_dir: Path) -> dict:
    """
    Generate a synthetic #00B140 chroma-green test subject containing:
    - Fine 1px dark hair strands (anti-aliased against green)
    - Pure white collar / lace panel
    - Pale yellow scarf / highlight (#F6E27F)
    - Crimson sneaker silhouette with >=12% pure green margin below sole
    Run chroma_key_despill_rgba + composite onto deep burgundy (#4E1420) backdrop,
    and output a side-by-side QA image for visual inspection.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 640
    green = (0, 177, 64)  # #00B140

    img = Image.new("RGB", (w, h), green)
    dr = ImageDraw.Draw(img)

    # Subject head + fine hair strands
    dr.ellipse((250, 90, 390, 230), fill=(42, 32, 28))
    for i in range(-18, 19, 3):
        dr.line((320 + i * 2, 110, 320 + i * 5, 195 + abs(i) * 2), fill=(26, 20, 18), width=2)
    # Face skin
    dr.ellipse((275, 125, 365, 225), fill=(195, 152, 126))
    # Pure white lace collar / top
    dr.rounded_rectangle((240, 235, 400, 355), radius=24, fill=(252, 252, 252))
    # Pale yellow fashion vest / scarf (#F6E27F) — stress-tests yellow preservation on green screen!
    dr.polygon([(255, 250), (385, 250), (370, 385), (270, 385)], fill=(246, 226, 127))
    # Dark trousers
    dr.rectangle((268, 385, 314, 515), fill=(32, 36, 48))
    dr.rectangle((326, 385, 372, 515), fill=(32, 36, 48))
    # Rounded crimson/white sneakers with >=14% green margin below soles (h=640 -> sole at y=545)
    dr.rounded_rectangle((256, 512, 318, 545), radius=12, fill=(205, 32, 40))
    dr.rounded_rectangle((256, 535, 318, 548), radius=6, fill=(245, 245, 248))
    dr.rounded_rectangle((322, 512, 384, 545), radius=12, fill=(205, 32, 40))
    dr.rounded_rectangle((322, 535, 384, 548), radius=6, fill=(245, 245, 248))

    # Simulate slight camera green spill / anti-alias edge blur
    rgb_np = np.array(img, dtype=np.uint8)
    rgba = chroma_key_despill_rgba(rgb_np)

    # Composite onto deep crimson/burgundy card backdrop (#4E1420)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[..., 0], bg[..., 1], bg[..., 2] = 78.0, 20.0, 32.0
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    comp = np.clip(rgba[..., :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)

    # Side-by-side QA strip: Left = #00B140 Input, Center = Alpha Matte, Right = Despilled Composite
    qa = Image.new("RGB", (w * 3, h))
    qa.paste(Image.fromarray(rgb_np), (0, 0))
    alpha_vis = np.repeat(rgba[..., 3:4], 3, axis=2)
    qa.paste(Image.fromarray(alpha_vis), (w, 0))
    qa.paste(Image.fromarray(comp), (w * 2, 0))
    qa_path = out_dir / "greenscreen_selftest_qa.png"
    qa.save(qa_path)

    # Quantitative checks: background alpha ~0, yellow & white alpha == 255, sole intact
    bg_alpha_mean = float(rgba[10:40, 10:40, 3].mean())
    white_alpha = int(rgba[270, 248, 3])
    yellow_alpha = int(rgba[310, 320, 3])
    sole_alpha = int(rgba[540, 285, 3])
    return {
        "ok": bg_alpha_mean < 1.0 and white_alpha == 255 and yellow_alpha == 255 and sole_alpha == 255,
        "qa_image": str(qa_path.resolve()),
        "bg_alpha_mean": round(bg_alpha_mean, 3),
        "white_alpha": white_alpha,
        "yellow_alpha": yellow_alpha,
        "sole_alpha": sole_alpha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chroma-green (#00B140) 720° orbital frame-bank extractor & 180° peak-velocity swap compositor."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Key + despill a chroma-green orbital video into a 1°-indexed RGBA frame-bank")
    p_ext.add_argument("--input", required=True, help="Input green-screen MP4")
    p_ext.add_argument("--outdir", required=True, help="Output frame-bank directory")
    p_ext.add_argument("--degrees", type=int, default=720, help="Total orbital degrees (default: 720 for 2 full spins)")
    p_ext.add_argument("--start-frame", type=int, default=0)
    p_ext.add_argument("--end-frame", type=int, default=None)
    p_ext.add_argument("--front-offset-deg", type=float, default=0.0, help="Phase shift so deg_000 aligns to pure front")
    p_ext.add_argument("--drop-frames", default="", help="Comma-separated blink/glitch frame indices to interpolate over")
    p_ext.add_argument("--key-low", type=float, default=0.055)
    p_ext.add_argument("--key-high", type=float, default=0.21)
    p_ext.add_argument("--despill", type=float, default=0.92)

    p_swp = sub.add_parser("swap-compose", help="Compose 2+ 720° frame-banks with 180° peak-velocity seam swaps")
    p_swp.add_argument("--banks", nargs="+", required=True, help="List of frame-bank directories")
    p_swp.add_argument("--output", required=True, help="Output MP4 path")
    p_swp.add_argument("--fps", type=int, default=30)
    p_swp.add_argument("--beat-sec", type=float, default=2.22)
    p_swp.add_argument("--bg", default="#1A1216", help="Background hex color")

    p_tst = sub.add_parser("self-test", help="Run synthetic green-screen hair/white/yellow/sole QA self-test")
    p_tst.add_argument("--outdir", default="/tmp/greenscreen_selftest")

    args = parser.parse_args()
    if args.cmd == "extract":
        drops = {int(x) for x in args.drop_frames.split(",") if x.strip()}
        res = extract_bank(
            Path(args.input),
            Path(args.outdir),
            degrees=args.degrees,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            front_offset_deg=args.front_offset_deg,
            drop_frames=drops,
            key_low=args.key_low,
            key_high=args.key_high,
            despill=args.despill,
        )
    elif args.cmd == "swap-compose":
        res = compose_swap_reel(
            [Path(b) for b in args.banks],
            Path(args.output),
            fps=args.fps,
            beat_sec=args.beat_sec,
            bg_hex=args.bg,
        )
    else:
        res = run_self_test(Path(args.outdir))

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
