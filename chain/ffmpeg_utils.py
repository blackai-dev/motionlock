#!/usr/bin/env python3
"""
MotionLock v0.4 — Cross-Platform Local FFmpeg Utilities (MIT)

Works on macOS, Linux, and Windows with standard ffmpeg/ffprobe on PATH:
  - probe_video(): inspect resolution, fps, duration, frame count, audio stream
  - extract_last_frame(): pixel-exact final frame PNG for zero-seam I2V chaining
  - make_contact_sheet(): evenly spaced grid PNG for visual QA before extending
  - stitch_chain(): frame-exact concat dropping duplicate frame 0 at joins
                    + smooth audio crossfades + broadcast loudness normalization
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Sequence


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc


def probe_video(video_path: str | os.PathLike) -> dict:
    """Return video metadata dict: width, height, fps, nb_frames, duration, has_audio."""
    vp = str(video_path)
    out = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", vp,
    ]).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise ValueError(f"No video stream found in {vp}")

    fps_raw = v_stream.get("r_frame_rate", "24/1")
    num, den = (int(x) for x in fps_raw.split("/")) if "/" in fps_raw else (int(float(fps_raw)), 1)
    fps = float(num) / max(1, den)
    duration = float(v_stream.get("duration") or data.get("format", {}).get("duration") or 0.0)
    nb_frames_raw = v_stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else max(1, int(round(duration * fps)))

    return {
        "path": str(Path(vp).resolve()),
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "fps": round(fps, 4),
        "nb_frames": nb_frames,
        "duration": round(duration, 4),
        "has_audio": a_stream is not None,
    }


def extract_last_frame(video_path: str | os.PathLike, out_png: str | os.PathLike) -> str:
    """Extract the exact final video frame to PNG, even when audio outlasts video (e.g. Google Flow MP4s)."""
    vp = str(video_path)
    op = Path(out_png)
    op.parent.mkdir(parents=True, exist_ok=True)
    if op.exists():
        op.unlink()

    # Fast path: seek 0.6s before EOF, reverse only that tiny tail (~15 frames), take frame 0 = exact last video frame.
    try:
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-sseof", "-0.6", "-i", vp,
            "-an", "-vf", "reverse", "-frames:v", "1", str(op),
        ])
    except RuntimeError:
        pass

    # Fallback: exact frame-index selection from ffprobe nb_frames
    if not op.exists() or op.stat().st_size == 0:
        info = probe_video(vp)
        last_idx = max(0, info["nb_frames"] - 1)
        _run([
            "ffmpeg", "-y", "-v", "error", "-i", vp,
            "-an", "-vf", f"select='eq(n\\,{last_idx})'", "-vsync", "0", "-frames:v", "1", str(op),
        ])

    if not op.exists() or op.stat().st_size == 0:
        raise RuntimeError(f"Failed to extract last frame from {vp}")
    return str(op.resolve())


def make_contact_sheet(
    video_path: str | os.PathLike,
    out_png: str | os.PathLike,
    cols: int = 3,
    rows: int = 2,
    tile_width: int = 480,
) -> str:
    """Render an evenly spaced cols x rows contact sheet PNG for rapid visual QA."""
    info = probe_video(video_path)
    total = max(1, info["nb_frames"])
    n_tiles = max(1, cols * rows)
    if n_tiles == 1 or total <= 1:
        indices = [0]
    else:
        indices = sorted({min(total - 1, int(round(i * (total - 1) / (n_tiles - 1)))) for i in range(n_tiles)})
        while len(indices) < n_tiles:
            indices.append(total - 1)

    tile_h = max(2, int(round(tile_width * info["height"] / max(1, info["width"]))) // 2 * 2)
    expr = "+".join(f"eq(n,{idx})" for idx in indices)
    op = Path(out_png)
    op.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
        "-vf", f"select='{expr}',scale={tile_width}:{tile_h},tile={cols}x{rows}:padding=4:color=black",
        "-vsync", "0", "-frames:v", "1", str(op),
    ])
    return str(op.resolve())


def stitch_chain(
    segment_paths: Sequence[str | os.PathLike],
    out_mp4: str | os.PathLike,
    fps: int = 24,
    width: int = 1280,
    height: int = 720,
    drop_join_duplicate: bool = True,
    audio_xfade_sec: float = 0.08,
    loudnorm: bool = True,
    crf: int = 16,
) -> dict:
    """
    Seamlessly concatenate chained video segments locally:
      - Normalizes fps, scale, SAR=1
      - Drops duplicate frame 0 on segments 1..N-1 (where segment k starts on segment k-1's last frame)
      - Crossfades audio cleanly across seams (generates silent tracks for muted segments if mixed)
      - Optionally normalizes final loudness to -16 LUFS for social playback
    """
    segs = [str(Path(p).resolve()) for p in segment_paths]
    if not segs:
        raise ValueError("stitch_chain requires at least 1 segment")

    infos = [probe_video(p) for p in segs]
    op = Path(out_mp4)
    op.parent.mkdir(parents=True, exist_ok=True)

    if len(segs) == 1:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", segs[0], "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
        if infos[0]["has_audio"]:
            if loudnorm:
                cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
            cmd += ["-c:a", "aac", "-b:a", "160k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", str(op)]
        _run(cmd)
        return probe_video(op)

    any_audio = any(inf["has_audio"] for inf in infos)
    inputs: list[str] = []
    for p in segs:
        inputs += ["-i", p]

    filters: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []
    trim_sec = 1.0 / max(1, fps)

    for idx, inf in enumerate(infos):
        v_chain = f"[{idx}:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        if idx > 0 and drop_join_duplicate:
            v_chain += ",trim=start_frame=1"
        v_chain += f",setpts=PTS-STARTPTS[v{idx}]"
        filters.append(v_chain)
        v_labels.append(f"[v{idx}]")

        if any_audio:
            dur = max(0.2, inf["duration"])
            if inf["has_audio"]:
                start_a = trim_sec if (idx > 0 and drop_join_duplicate) else 0.0
                end_a = max(start_a + 0.15, dur)
                filters.append(
                    f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,atrim={start_a:.4f}:{end_a:.4f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                sil_dur = max(0.15, dur - (trim_sec if (idx > 0 and drop_join_duplicate) else 0.0))
                filters.append(
                    f"anullsrc=r=48000:cl=stereo:d={sil_dur:.4f}[a{idx}]"
                )
            a_labels.append(f"[a{idx}]")

    filters.append(f"{''.join(v_labels)}concat=n={len(segs)}:v=1:a=0[vout]")

    cmd = ["ffmpeg", "-y", "-v", "error", *inputs]
    if any_audio:
        prev = a_labels[0]
        for idx in range(1, len(a_labels)):
            nxt = a_labels[idx]
            out_lbl = f"[ax{idx}]"
            if audio_xfade_sec > 0:
                filters.append(f"{prev}{nxt}acrossfade=d={audio_xfade_sec:.3f}:c1=tri:c2=tri{out_lbl}")
            else:
                filters.append(f"{prev}{nxt}concat=n=2:v=0:a=1{out_lbl}")
            prev = out_lbl
        if loudnorm:
            filters.append(f"{prev}loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
        else:
            filters.append(f"{prev}anull[aout]")
        cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]", "-map", "[aout]"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium"]
        cmd += ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(op)]
    else:
        cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
        cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart", str(op)]

    _run(cmd)
    return probe_video(op)
