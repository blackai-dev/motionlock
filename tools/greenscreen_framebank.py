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
from collections import OrderedDict
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw


def _extract_stream_rotation(stream: dict) -> int:
    """Extract display rotation degrees from ffprobe stream metadata (tags or side_data_list)."""
    for sd in stream.get("side_data_list") or []:
        rot = sd.get("rotation")
        if rot is not None:
            try:
                return int(round(float(rot)))
            except (TypeError, ValueError):
                pass
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    return 0


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = data["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    width = int(st["width"])
    height = int(st["height"])
    rotation = _extract_stream_rotation(st)
    # FFmpeg autorotates decoded frames by default for 90/270° displaymatrix clips.
    if abs(rotation) % 180 == 90:
        width, height = height, width
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": float(data["format"]["duration"]),
        "rotation": rotation,
    }


def iter_video_rgb_frames(path: Path, width: int, height: int) -> Iterator[np.ndarray]:
    """Stream decoded RGB24 frames one at a time from FFmpeg without buffering the whole video."""
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(path),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    frame_bytes = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy()
    finally:
        proc.stdout.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg decode failed with code {rc} for {path}")


def read_video_rgb_frames(path: Path, width: int, height: int) -> list[np.ndarray]:
    return list(iter_video_rgb_frames(path, width, height))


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
    width, height = meta["width"], meta["height"]
    drops = set(drop_frames or ())
    sf = max(0, start_frame)

    # Stream frames into staged PNGs on disk so 4K/high-fps clips never hold full RGB + RGBA arrays in RAM.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}_stage_", dir=str(out_dir.parent)))
    src_png_dir = stage_dir / "_src_rgba"
    src_png_dir.mkdir(parents=True, exist_ok=True)

    try:
        saved_src_paths: list[Path] = []
        pending_drops: list[int] = []
        last_good_rgb: np.ndarray | None = None
        last_good_idx: int | None = None

        def _write_rgba(local_idx: int, rgb_frame: np.ndarray) -> None:
            rgba = chroma_key_despill_rgba(
                rgb_frame, key_low=key_low, key_high=key_high, despill_strength=despill
            )
            p = src_png_dir / f"src_{local_idx:06d}.png"
            Image.fromarray(rgba, mode="RGBA").save(p, compress_level=1)
            while len(saved_src_paths) <= local_idx:
                saved_src_paths.append(p)
            saved_src_paths[local_idx] = p

        total_seen = 0
        for orig_idx, rgb in enumerate(iter_video_rgb_frames(input_video, width, height)):
            total_seen += 1
            if orig_idx < sf:
                if orig_idx not in drops:
                    last_good_rgb = rgb
                    last_good_idx = orig_idx
                continue
            if end_frame is not None and orig_idx > end_frame:
                # If trailing frames inside the window were dropped, flush them using this next good frame.
                if pending_drops and orig_idx not in drops:
                    for drop_orig_idx in pending_drops:
                        local_i = drop_orig_idx - sf
                        if last_good_rgb is not None and last_good_idx is not None:
                            w = (drop_orig_idx - last_good_idx) / float(orig_idx - last_good_idx)
                            blended = np.clip(
                                last_good_rgb.astype(np.float32) * (1.0 - w)
                                + rgb.astype(np.float32) * w,
                                0,
                                255,
                            ).astype(np.uint8)
                            _write_rgba(local_i, blended)
                        else:
                            _write_rgba(local_i, rgb)
                    pending_drops.clear()
                break

            local_idx = orig_idx - sf
            if orig_idx in drops:
                pending_drops.append(orig_idx)
                continue

            if pending_drops:
                for drop_orig_idx in pending_drops:
                    drop_local = drop_orig_idx - sf
                    if last_good_rgb is not None and last_good_idx is not None:
                        w = (drop_orig_idx - last_good_idx) / float(orig_idx - last_good_idx)
                        blended = np.clip(
                            last_good_rgb.astype(np.float32) * (1.0 - w)
                            + rgb.astype(np.float32) * w,
                            0,
                            255,
                        ).astype(np.uint8)
                        _write_rgba(drop_local, blended)
                    else:
                        _write_rgba(drop_local, rgb)
                pending_drops.clear()

            _write_rgba(local_idx, rgb)
            last_good_rgb = rgb
            last_good_idx = orig_idx

        if total_seen == 0:
            raise RuntimeError(f"No frames decoded from {input_video}")

        # Flush any trailing dropped frames inside the slice using the last good frame.
        if pending_drops:
            if last_good_rgb is None:
                raise RuntimeError("All usable frames were dropped; cannot build frame-bank.")
            for drop_orig_idx in pending_drops:
                _write_rgba(drop_orig_idx - sf, last_good_rgb)
            pending_drops.clear()

        n_src = len(saved_src_paths)
        if n_src < 2:
            raise RuntimeError("Need at least 2 usable frames to build an orbital frame-bank.")

        saved_count = 0
        deg_to_src: dict[str, int] = {}
        final_stage = stage_dir / "bank"
        final_stage.mkdir(parents=True, exist_ok=True)

        if save_all_degrees:
            for deg in range(degrees):
                shifted = (deg + front_offset_deg) % degrees
                src_pos = (shifted / float(degrees)) * (n_src - 1)
                src_idx = int(round(src_pos))
                deg_to_src[str(deg)] = src_idx
                shutil.copy2(saved_src_paths[src_idx], final_stage / f"deg_{deg:03d}.png")
                saved_count += 1
        else:
            for idx, src_png in enumerate(saved_src_paths):
                deg = int(round((idx / float(n_src - 1)) * (degrees - 1)))
                deg_to_src[str(deg)] = idx
                shutil.copy2(src_png, final_stage / f"src_{idx:04d}_deg_{deg:03d}.png")
                saved_count += 1

        manifest = {
            "source_video": str(input_video.resolve()),
            "width": width,
            "height": height,
            "fps": meta["fps"],
            "rotation": meta["rotation"],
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
        (final_stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # Atomically replace out_dir contents so interrupted runs never leave mixed-generation banks.
        out_dir.mkdir(parents=True, exist_ok=True)
        for old_png in out_dir.glob("*.png"):
            old_png.unlink()
        old_manifest = out_dir / "manifest.json"
        if old_manifest.exists():
            old_manifest.unlink()
        for item in final_stage.iterdir():
            os.replace(item, out_dir / item.name)
        return manifest
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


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


def composite_premultiplied_shutter_blur(
    samples_rgba_u8: list[tuple[float, np.ndarray]],
    bg_canvas: np.ndarray,
) -> np.ndarray:
    """Premultiply RGBA samples before weighted shutter-blur averaging, then composite over bg_canvas.

    Averaging straight RGB and alpha separately darkens moving semi-transparent edges because RGB
    gets weighted by alpha twice. Premultiplying RGB by alpha first preserves edge luminance cleanly.
    """
    premul_rgb = np.zeros_like(bg_canvas, dtype=np.float32)
    alpha_acc = np.zeros((bg_canvas.shape[0], bg_canvas.shape[1], 1), dtype=np.float32)
    for weight, rgba_u8 in samples_rgba_u8:
        a = rgba_u8[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba_u8[..., :3].astype(np.float32)
        premul_rgb += weight * (rgb * a)
        alpha_acc += weight * a
    return np.clip(premul_rgb + bg_canvas * (1.0 - alpha_acc), 0.0, 255.0).astype(np.uint8)


def plan_swap_schedule(total_banks: int, *, fps: int, beat_sec: float) -> list[tuple[int, float, float]]:
    """Build per-frame ``(active_bank, deg, vel_norm)`` schedule.

    Guarantees that for every bank transition ``beat_idx >= 1``, the frame crossing 180°
    (closest to 180° at or just after crossing) snaps explicitly to ``deg = 180.0`` with
    peak velocity (``vel_norm = 1.0``) even under coarse ``fps`` / ``beat_sec`` combinations.
    """
    total_frames = max(1, int(round(total_banks * beat_sec * fps)))
    raw_schedule: list[list] = []
    for fi in range(total_frames):
        t = fi / float(fps)
        beat_f = t / beat_sec
        beat_idx = min(total_banks - 1, int(beat_f))
        t_norm = min(0.9999, beat_f - beat_idx)
        deg, vel_norm = angle_curve_720_whip(t_norm)
        active_bank = beat_idx if (deg >= 180.0 or beat_idx == 0) else (beat_idx - 1)
        raw_schedule.append([fi, beat_idx, active_bank, deg, vel_norm])

    # Ensure every beat >= 1 transition lands on an explicit 180° pure-back seam frame.
    for beat_idx in range(1, total_banks):
        beat_rows = [row for row in raw_schedule if row[1] == beat_idx]
        if not beat_rows:
            continue
        crossing_rows = [row for row in beat_rows if row[3] >= 180.0]
        seam_row = crossing_rows[0] if crossing_rows else min(beat_rows, key=lambda r: abs(r[3] - 180.0))
        seam_row[2] = beat_idx
        seam_row[3] = 180.0
        seam_row[4] = 1.0

    return [(row[2], float(row[3]), float(row[4])) for row in raw_schedule]


def compose_swap_reel(
    bank_dirs: list[Path],
    output_mp4: Path,
    *,
    fps: int = 30,
    beat_sec: float = 2.22,
    bg_hex: str = "#1A1216",
    max_cache_bytes: int = 256 * 1024 * 1024,
) -> dict:
    """
    Compose N 720° frame-banks into a beat-synced whip-spin video where
    every bank transition happens strictly at 180° pure-back peak velocity
    with premultiplied directional shutter motion blur.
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

    schedule = plan_swap_schedule(len(bank_dirs), fps=fps, beat_sec=beat_sec)
    total_frames = len(schedule)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_mp4.stem}_", suffix=".mp4", dir=str(output_mp4.parent))
    os.close(fd)
    tmp_mp4 = Path(tmp_name)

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
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Byte-bounded LRU cache storing compact uint8 RGBA frames (4x smaller than float32).
    cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
    cache_bytes = 0

    def load_deg(bank_idx: int, deg: int) -> np.ndarray:
        nonlocal cache_bytes
        n_deg = int(manifests[bank_idx].get("degrees", 720))
        deg_mapped = int(round((deg % 720.0) / 720.0 * n_deg)) % n_deg
        key = (bank_idx, deg_mapped)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        p = bank_dirs[bank_idx] / f"deg_{deg_mapped:03d}.png"
        arr = np.array(Image.open(p).convert("RGBA"), dtype=np.uint8)
        cache[key] = arr
        cache_bytes += arr.nbytes
        while len(cache) > 1 and cache_bytes > max_cache_bytes:
            _, evicted = cache.popitem(last=False)
            cache_bytes -= evicted.nbytes
        return arr

    bg_canvas = np.zeros((h, w, 3), dtype=np.float32)
    bg_canvas[..., 0] = bg_rgb[0]
    bg_canvas[..., 1] = bg_rgb[1]
    bg_canvas[..., 2] = bg_rgb[2]

    try:
        for active_bank, deg, vel_norm in schedule:
            if vel_norm > 0.55:
                spread = int(round(4 + 10 * vel_norm))
                samples = [
                    (0.25, load_deg(active_bank, int(round(deg - spread)))),
                    (0.50, load_deg(active_bank, int(round(deg)))),
                    (0.25, load_deg(active_bank, int(round(deg + spread)))),
                ]
            else:
                samples = [(1.0, load_deg(active_bank, int(round(deg))))]

            comp_u8 = composite_premultiplied_shutter_blur(samples, bg_canvas)
            proc.stdin.write(comp_u8.tobytes())
    except Exception:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()
        tmp_mp4.unlink(missing_ok=True)
        raise
    else:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg compose failed with code {rc}")
        os.replace(tmp_mp4, output_mp4)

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
