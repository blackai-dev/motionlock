#!/usr/bin/env python3
"""
MotionLock v0.4 — Cross-Platform Local FFmpeg Utilities (MIT)

Works on macOS and Linux with standard ffmpeg/ffprobe on PATH:
  - probe_video(): inspect resolution, fps, duration, frame count, audio stream
  - extract_last_frame(): pixel-exact final frame PNG for zero-seam I2V chaining
  - make_contact_sheet(): evenly spaced grid PNG for visual QA before extending
  - compare_stack(): top/bottom or side-by-side comparison MP4 with accurate luma/chroma scaling
  - detect_scene_cuts(): pure-FFmpeg cut-point detector + shot timeline + optional shot-midpoint sheet
  - stitch_chain(): frame-exact concat dropping duplicate frame 0 at joins
                    + smooth audio crossfades + broadcast loudness normalization
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

_SIZE_RE = re.compile(r"^([1-9]\d*)[x:]([1-9]\d*)$")
_ACCURATE_SCALE_FLAGS = "accurate_rnd+full_chroma_int+full_chroma_inp"
_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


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
        "video_start_time": round(float(v_stream.get("start_time") or 0.0), 6),
        "has_audio": a_stream is not None,
        "audio_duration": round(float(a_stream.get("duration") or 0.0), 4) if a_stream else 0.0,
        "audio_start_time": round(float(a_stream.get("start_time") or 0.0), 6) if a_stream else 0.0,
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


def extract_first_frame(video_path: str | os.PathLike, out_png: str | os.PathLike) -> str:
    """Extract frame 0 of a video to PNG for seam verification."""
    vp = str(video_path)
    op = Path(out_png)
    op.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", vp,
        "-an", "-frames:v", "1", str(op),
    ])
    if not op.exists() or op.stat().st_size == 0:
        raise RuntimeError(f"Failed to extract first frame from {vp}")
    return str(op.resolve())


def _parse_rgb_size(size: str) -> tuple[int, int]:
    """Validate 'WxH' (or 'W:H') positive integer dimensions for raw RGB24 decoding."""
    if not isinstance(size, str):
        raise ValueError(f"size must be a 'WxH' string (got {type(size).__name__})")
    m = _SIZE_RE.match(size.strip())
    if not m:
        raise ValueError(f"Invalid size {size!r}: expected positive 'WxH' dimensions (e.g. '160x90')")
    return int(m.group(1)), int(m.group(2))


def measure_seam_mae(frame_a_png: str | os.PathLike, frame_b_png: str | os.PathLike, size: str = "160x90") -> float:
    """
    Compute mean absolute RGB difference (0.0 = identical, 255.0 = max opposite) between
    two single-frame images (typically segment k-1's extracted last frame and segment k's
    extracted first frame) using ffmpeg raw RGB24 decode (no extra deps).

    Raises ValueError if either input decodes to more than one frame (e.g. MP4/MOV/animated
    GIF/WebP) or produces an unexpected byte length. For comparing two video files directly,
    use ``measure_video_seam_mae(prev_mp4, next_mp4)``.
    """
    w, h = _parse_rgb_size(size)
    expected_bytes = w * h * 3

    def _decode_rgb(path: str | os.PathLike) -> bytes:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(path),
                "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vsync", "0", "-frames:v", "2",
                "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"Failed to decode RGB seam frame {path}: {proc.stderr.decode(errors='ignore')}")
        raw = proc.stdout
        if len(raw) > expected_bytes:
            raise ValueError(
                f"measure_seam_mae expects single-frame images ({expected_bytes} bytes at {w}x{h}), "
                f"but {path} decoded to multiple frames ({len(raw)} bytes). "
                "Extract frames first or call measure_video_seam_mae(prev_mp4, next_mp4)."
            )
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Unexpected decoded RGB24 frame size for {path}: got {len(raw)} bytes, "
                f"expected {expected_bytes} bytes for {w}x{h}."
            )
        return raw

    a = _decode_rgb(frame_a_png)
    b = _decode_rgb(frame_b_png)
    total = sum(abs(x - y) for x, y in zip(a, b))
    return round(total / expected_bytes, 3)


def measure_video_seam_mae(
    prev_video: str | os.PathLike,
    next_video: str | os.PathLike,
    size: str = "160x90",
) -> float:
    """
    Compute mean absolute RGB difference between ``prev_video``'s last frame and
    ``next_video``'s first frame by extracting both single-frame PNGs first.
    """
    _parse_rgb_size(size)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        prev_last = extract_last_frame(prev_video, tmp / "prev_last.png")
        next_first = extract_first_frame(next_video, tmp / "next_first.png")
        return measure_seam_mae(prev_last, next_first, size=size)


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
        "-vf", f"select='{expr}',scale={tile_width}:{tile_h}:flags={_ACCURATE_SCALE_FLAGS},tile={cols}x{rows}:padding=4:color=black",
        "-vsync", "0", "-frames:v", "1", str(op),
    ])
    return str(op.resolve())


def _even(val: int) -> int:
    return max(2, int(round(val)) // 2 * 2)


def compare_stack(
    video_a: str | os.PathLike,
    video_b: str | os.PathLike,
    out_mp4: str | os.PathLike,
    layout: str = "hstack",
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    audio_from: str = "a",
    crf: int = 17,
) -> dict:
    """
    Stack two videos side-by-side ('hstack') or top/bottom ('vstack') for visual QA
    (e.g. source reference vs 3D white-model).

    Uses FFmpeg accurate_rnd+full_chroma_int+full_chroma_inp scaling throughout so
    frames never suffer the ~1.5-level luma darkening caused by OpenCV decode/encode loops.
    """
    lay = (layout or "hstack").strip().lower()
    if lay not in ("hstack", "vstack"):
        raise ValueError(f"layout must be 'hstack' or 'vstack' (got {layout!r})")
    aud = (audio_from or "a").strip().lower()
    if aud not in ("a", "b", "none"):
        raise ValueError(f"audio_from must be 'a', 'b', or 'none' (got {audio_from!r})")

    pa = str(Path(video_a).resolve())
    pb = str(Path(video_b).resolve())
    info_a = probe_video(pa)
    info_b = probe_video(pb)
    target_fps = float(fps) if fps and fps > 0 else float(info_a["fps"] or 30.0)

    if lay == "hstack":
        panel_h = _even(height if height else info_a["height"])
        if width:
            panel_w = _even(width)
            scale_expr = (
                f"scale={panel_w}:{panel_h}:force_original_aspect_ratio=decrease:flags={_ACCURATE_SCALE_FLAGS},"
                f"pad={panel_w}:{panel_h}:(ow-iw)/2:(oh-ih)/2:color=black"
            )
        else:
            scale_expr = f"scale=-2:{panel_h}:flags={_ACCURATE_SCALE_FLAGS}"
    else:
        panel_w = _even(width if width else info_a["width"])
        if height:
            panel_h = _even(height)
            scale_expr = (
                f"scale={panel_w}:{panel_h}:force_original_aspect_ratio=decrease:flags={_ACCURATE_SCALE_FLAGS},"
                f"pad={panel_w}:{panel_h}:(ow-iw)/2:(oh-ih)/2:color=black"
            )
        else:
            scale_expr = f"scale={panel_w}:-2:flags={_ACCURATE_SCALE_FLAGS}"

    filter_complex = (
        f"[0:v]fps={target_fps:.6g},{scale_expr},setsar=1,setpts=PTS-STARTPTS[va];"
        f"[1:v]fps={target_fps:.6g},{scale_expr},setsar=1,setpts=PTS-STARTPTS[vb];"
        f"[va][vb]{lay}=inputs=2:shortest=1[vout]"
    )

    op = Path(out_mp4)
    op.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", pa, "-i", pb,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
    ]
    if aud == "a" and info_a["has_audio"]:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    elif aud == "b" and info_b["has_audio"]:
        cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    else:
        cmd += ["-an"]

    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-preset", "medium", "-movflags", "+faststart", str(op),
    ]
    _run(cmd)
    meta = probe_video(op)
    meta["layout"] = lay
    meta["video_a"] = pa
    meta["video_b"] = pb
    return meta


def detect_scene_cuts(
    video_path: str | os.PathLike,
    threshold: float = 0.35,
    min_gap_sec: float = 0.2,
    out_sheet_png: str | os.PathLike | None = None,
    cols: int = 4,
    tile_width: int = 360,
) -> dict:
    """
    Detect camera cut timestamps in a video using FFmpeg's native scene-change filter
    (zero extra Python dependencies) and build a per-shot timeline for multi-cut prompts.

    Optionally renders a contact sheet showing one midpoint frame per detected shot.
    """
    if not (0.0 < float(threshold) < 1.0):
        raise ValueError(f"threshold must be between 0 and 1 (got {threshold!r})")
    if float(min_gap_sec) < 0.0:
        raise ValueError(f"min_gap_sec must be >= 0 (got {min_gap_sec!r})")

    vp = str(Path(video_path).resolve())
    info = probe_video(vp)
    fps = float(info["fps"] or 30.0)
    duration = float(info["duration"] or 0.0)

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-v", "info", "-i", vp,
            "-an", "-vf", f"select='gt(scene,{float(threshold):.4f})',showinfo",
            "-vsync", "0", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Scene cut detection failed ({proc.returncode}): {proc.stderr.strip()}")

    raw_times: list[float] = []
    for line in proc.stderr.splitlines():
        if "showinfo" not in line or "pts_time:" not in line:
            continue
        m = _PTS_TIME_RE.search(line)
        if m:
            raw_times.append(float(m.group(1)))

    cuts: list[dict] = []
    last_t = -1e9
    for t in sorted(raw_times):
        if t <= 0.05 or (duration > 0 and t >= duration - 0.05):
            continue
        if t - last_t < float(min_gap_sec):
            continue
        cuts.append({
            "time_sec": round(t, 3),
            "frame": int(round(t * fps)),
        })
        last_t = t

    boundaries = [0.0] + [c["time_sec"] for c in cuts] + [round(duration, 3)]
    shots: list[dict] = []
    for idx in range(len(boundaries) - 1):
        s, e = boundaries[idx], boundaries[idx + 1]
        if e <= s and idx > 0:
            continue
        shots.append({
            "shot_index": len(shots) + 1,
            "start_sec": round(s, 3),
            "end_sec": round(e, 3),
            "duration_sec": round(max(0.0, e - s), 3),
        })

    sheet_path: str | None = None
    if out_sheet_png is not None and shots:
        total = max(1, int(info["nb_frames"]))
        indices: list[int] = []
        for sh in shots:
            mid = 0.5 * (sh["start_sec"] + sh["end_sec"])
            fidx = min(total - 1, max(0, int(round(mid * fps))))
            if not indices or fidx != indices[-1]:
                indices.append(fidx)
        n_cols = max(1, min(int(cols), len(indices)))
        n_rows = max(1, int(math.ceil(len(indices) / float(n_cols))))
        tile_h = _even(tile_width * info["height"] / max(1, info["width"]))
        expr = "+".join(f"eq(n,{idx})" for idx in indices)
        op = Path(out_sheet_png)
        op.parent.mkdir(parents=True, exist_ok=True)
        _run([
            "ffmpeg", "-y", "-v", "error", "-i", vp,
            "-vf", f"select='{expr}',scale={_even(tile_width)}:{tile_h}:flags={_ACCURATE_SCALE_FLAGS},tile={n_cols}x{n_rows}:padding=4:color=black",
            "-vsync", "0", "-frames:v", "1", str(op),
        ])
        sheet_path = str(op.resolve())

    return {
        "video": vp,
        "fps": info["fps"],
        "duration": info["duration"],
        "threshold": float(threshold),
        "min_gap_sec": float(min_gap_sec),
        "cut_count": len(cuts),
        "cuts": cuts,
        "shots": shots,
        "sheet_png": sheet_path,
    }


def stitch_chain(
    segment_paths: Sequence[str | os.PathLike],
    out_mp4: str | os.PathLike,
    fps: int = 24,
    width: int = 1280,
    height: int = 720,
    drop_join_duplicate: bool | str = "auto",
    seam_dup_threshold_mae: float = 18.0,
    audio_xfade_sec: float = 0.08,
    loudnorm: bool = True,
    crf: int = 16,
) -> dict:
    """
    Concatenate chained video segments locally with seam verification:
      - Normalizes fps, scale, SAR=1
      - Measures RGB MAE between prev_last_frame and next_first_frame at every join
      - Under drop_join_duplicate='auto' (default), drops next frame 0 ONLY when seam MAE <= threshold
        (flags `seam_warning: True` if the model deviated at frame 0 instead of blindly dropping it)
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
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", segs[0]]
        if infos[0]["has_audio"] and loudnorm:
            cmd += ["-vf", "setpts=PTS-STARTPTS"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
        if infos[0]["has_audio"]:
            if loudnorm:
                single_dur = infos[0]["duration"]
                av_offset = float(infos[0].get("audio_start_time", 0.0)) - float(infos[0].get("video_start_time", 0.0))
                a_parts = ["aresample=48000", "aformat=channel_layouts=mono|stereo"]
                if av_offset > 0.001:
                    delay_ms = round(av_offset * 1000.0)
                    a_parts.extend(["asetpts=PTS-STARTPTS", f"adelay={delay_ms}:all=1"])
                    if single_dur > 0:
                        a_parts.extend([f"apad=whole_dur={single_dur:.4f}", f"atrim=0:{single_dur:.4f}"])
                elif av_offset < -0.001:
                    start_a = -av_offset
                    if single_dur > 0:
                        a_parts.extend(["asetpts=PTS-STARTPTS", f"atrim={start_a:.4f}:{start_a + single_dur:.4f}", "asetpts=PTS-STARTPTS"])
                    else:
                        a_parts.extend(["asetpts=PTS-STARTPTS", f"atrim=start={start_a:.4f}", "asetpts=PTS-STARTPTS"])
                a_parts.extend(["loudnorm=I=-16:TP=-1.5:LRA=11", "aresample=48000", "aformat=channel_layouts=mono|stereo"])
                if single_dur > 0:
                    a_parts.extend([f"atrim=0:{single_dur:.4f}", "asetpts=PTS-STARTPTS"])
                cmd += ["-af", ",".join(a_parts)]
            cmd += ["-c:a", "aac", "-b:a", "160k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", str(op)]
        _run(cmd)
        meta = probe_video(op)
        meta["seams"] = []
        return meta

    # Verify every seam before deciding whether to drop duplicate join frame 0
    seam_reports: list[dict] = []
    drop_flags: list[bool] = [False] * len(segs)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for idx in range(1, len(segs)):
            prev_last = extract_last_frame(segs[idx - 1], tmp / f"prev_{idx}.png")
            next_first = extract_first_frame(segs[idx], tmp / f"next_{idx}.png")
            mae = measure_seam_mae(prev_last, next_first)
            if drop_join_duplicate == "auto":
                should_drop = mae <= seam_dup_threshold_mae
            else:
                should_drop = bool(drop_join_duplicate)
            drop_flags[idx] = should_drop
            seam_reports.append({
                "join_index": idx,
                "from": Path(segs[idx - 1]).name,
                "to": Path(segs[idx]).name,
                "mae_rgb": mae,
                "dropped_dup_frame": should_drop,
                "seam_warning": mae > seam_dup_threshold_mae,
            })

    any_audio = any(inf["has_audio"] for inf in infos)
    inputs: list[str] = []
    for p in segs:
        inputs += ["-i", p]

    filters: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []
    trim_sec = 1.0 / max(1, fps)
    total_v_frames = 0

    for idx, inf in enumerate(infos):
        v_chain = f"[{idx}:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        if drop_flags[idx]:
            v_chain += ",trim=start_frame=1"
        v_chain += f",setpts=PTS-STARTPTS[v{idx}]"
        filters.append(v_chain)
        v_labels.append(f"[v{idx}]")

        v_frames = max(1, int(round(inf["duration"] * fps)) - (1 if drop_flags[idx] else 0))
        total_v_frames += v_frames
        if any_audio:
            # Lock each segment's audio length to its exact post-trim video duration AND preserve original A/V start offset
            seg_v_dur = v_frames / float(max(1, fps))
            fade_d = min(max(0.0, audio_xfade_sec * 0.25), seg_v_dur * 0.2)
            if inf["has_audio"]:
                av_offset = float(inf.get("audio_start_time", 0.0)) - float(inf.get("video_start_time", 0.0))
                trim_video_shift = trim_sec if drop_flags[idx] else 0.0
                # Net delay to apply after trimming: positive means audio starts AFTER video frame 0
                net_offset = av_offset - trim_video_shift
                a_parts = [f"[{idx}:a]aresample=48000", "aformat=channel_layouts=stereo", "asetpts=PTS-STARTPTS"]
                if net_offset > 0.001:
                    delay_ms = int(round(net_offset * 1000.0))
                    a_parts.append(f"adelay={delay_ms}|{delay_ms}")
                    a_parts.append(f"apad=whole_dur={seg_v_dur:.4f}")
                    a_parts.append(f"atrim=0:{seg_v_dur:.4f}")
                else:
                    start_a = max(0.0, -net_offset)
                    end_a = start_a + seg_v_dur
                    a_parts.append(f"atrim={start_a:.4f}:{end_a:.4f}")
                    a_parts.append("asetpts=PTS-STARTPTS")
                    a_parts.append(f"apad=whole_dur={seg_v_dur:.4f}")
                    a_parts.append(f"atrim=0:{seg_v_dur:.4f}")
                a_parts.append("asetpts=PTS-STARTPTS")
                if fade_d >= 0.005:
                    if idx > 0:
                        a_parts.append(f"afade=t=in:st=0:d={fade_d:.4f}")
                    if idx < len(infos) - 1:
                        fade_out_st = max(0.0, seg_v_dur - fade_d)
                        a_parts.append(f"afade=t=out:st={fade_out_st:.4f}:d={fade_d:.4f}")
                filters.append(",".join(a_parts) + f"[a{idx}]")
            else:
                filters.append(f"anullsrc=r=48000:cl=stereo:d={seg_v_dur:.4f}[a{idx}]")
            a_labels.append(f"[a{idx}]")

    filters.append(f"{''.join(v_labels)}concat=n={len(segs)}:v=1:a=0[vout]")

    cmd = ["ffmpeg", "-y", "-v", "error", *inputs]
    if any_audio:
        total_v_dur = total_v_frames / float(max(1, fps))
        filters.append(f"{''.join(a_labels)}concat=n={len(segs)}:v=0:a=1[aconcat]")
        if loudnorm:
            # loudnorm upsamples internally to 192kHz and on newer FFmpeg (7/8+) can pad a trailing tail;
            # resample back to 48kHz and lock final audio duration to the concatenated video length.
            filters.append(
                f"[aconcat]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total_v_dur:.4f},asetpts=PTS-STARTPTS[aout]"
            )
        else:
            filters.append("[aconcat]anull[aout]")
        cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]", "-map", "[aout]"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium"]
        cmd += ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(op)]
    else:
        cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
        cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart", str(op)]

    _run(cmd)
    meta = probe_video(op)
    meta["seams"] = seam_reports
    return meta
