#!/usr/bin/env python3
"""Unit tests for MotionLock QA utilities: compare_stack() and detect_scene_cuts()."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from chain.cli import main as cli_main
from chain.ffmpeg_utils import compare_stack, detect_scene_cuts, probe_video


def _make_color_clip(path: Path, color: str, duration: float = 1.0, width: int = 160, height: int = 120, fps: int = 24, with_audio: bool = False) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:d={duration}:r={fps}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]
    if with_audio:
        cmd += ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)
    return path


def _make_multicut_clip(path: Path, fps: int = 24) -> Path:
    """Create a 3.0s clip with 2 hard scene cuts at 1.0s and 2.0s (red -> blue -> green)."""
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c=red:s=160x120:d=1.0:r={fps}",
        "-f", "lavfi", "-i", f"color=c=blue:s=160x120:d=1.0:r={fps}",
        "-f", "lavfi", "-i", f"color=c=green:s=160x120:d=1.0:r={fps}",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_compare_stack_hstack_and_vstack(tmp_path: Path):
    va = _make_color_clip(tmp_path / "src.mp4", "red", duration=1.0, width=160, height=240, fps=24, with_audio=True)
    vb = _make_color_clip(tmp_path / "wm.mp4", "blue", duration=1.2, width=120, height=180, fps=30, with_audio=False)

    out_h = tmp_path / "cmp_h.mp4"
    meta_h = compare_stack(va, vb, out_h, layout="hstack", audio_from="a")
    assert out_h.is_file()
    assert meta_h["layout"] == "hstack"
    assert meta_h["width"] == 320
    assert meta_h["height"] == 240
    assert meta_h["has_audio"] is True
    assert 0.85 <= meta_h["duration"] <= 1.15

    out_v = tmp_path / "cmp_v.mp4"
    meta_v = compare_stack(va, vb, out_v, layout="vstack", audio_from="none")
    assert out_v.is_file()
    assert meta_v["layout"] == "vstack"
    assert meta_v["width"] == 160
    assert meta_v["height"] == 480
    assert meta_v["has_audio"] is False

    with pytest.raises(ValueError, match="layout"):
        compare_stack(va, vb, tmp_path / "bad.mp4", layout="diag")
    with pytest.raises(ValueError, match="audio_from"):
        compare_stack(va, vb, tmp_path / "bad2.mp4", audio_from="c")


def test_detect_scene_cuts_and_midpoint_sheet(tmp_path: Path):
    clip = _make_multicut_clip(tmp_path / "cuts.mp4", fps=24)
    sheet = tmp_path / "cuts_sheet.png"
    res = detect_scene_cuts(clip, threshold=0.35, min_gap_sec=0.2, out_sheet_png=sheet, cols=3, tile_width=160)

    assert res["cut_count"] == 2
    cut_times = [c["time_sec"] for c in res["cuts"]]
    assert abs(cut_times[0] - 1.0) <= 0.1
    assert abs(cut_times[1] - 2.0) <= 0.1

    assert len(res["shots"]) == 3
    assert res["shots"][0]["start_sec"] == 0.0
    assert res["shots"][-1]["end_sec"] == pytest.approx(res["duration"], abs=0.05)
    assert sheet.is_file() and sheet.stat().st_size > 0
    assert res["sheet_png"] == str(sheet.resolve())

    with pytest.raises(ValueError, match="threshold"):
        detect_scene_cuts(clip, threshold=1.5)


def test_cli_compare_and_cuts(tmp_path: Path, capsys):
    clip_a = _make_multicut_clip(tmp_path / "a.mp4", fps=24)
    clip_b = _make_color_clip(tmp_path / "b.mp4", "yellow", duration=1.0, width=160, height=120, fps=24)

    rc_cuts = cli_main(["cuts", str(clip_a), "--threshold", "0.35"])
    assert rc_cuts == 0
    cuts_json = json.loads(capsys.readouterr().out)
    assert cuts_json["cut_count"] == 2
    assert len(cuts_json["shots"]) == 3

    out_cmp = tmp_path / "cli_cmp.mp4"
    rc_cmp = cli_main(["compare", str(clip_a), str(clip_b), "-o", str(out_cmp), "--layout", "hstack", "--audio", "none"])
    assert rc_cmp == 0
    cmp_json = json.loads(capsys.readouterr().out)
    assert cmp_json["width"] == 320
    assert probe_video(out_cmp)["height"] == 120
