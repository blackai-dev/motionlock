"""Tests for MotionLock v0.5 Commercial Showcase Kit (tools/ + skills/director-prompt-core)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import greenscreen_framebank as gs  # noqa: E402


def test_chroma_key_preserves_white_yellow_and_removes_green():
    h, w = 64, 64
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # Pure #00B140 chroma green background
    rgb[:, :] = (0, 177, 64)
    # Pure white block
    rgb[10:25, 10:25] = (255, 255, 255)
    # Pale yellow (#F6E27F) block — must stay 100% opaque
    rgb[10:25, 35:50] = (246, 226, 127)
    # Crimson block
    rgb[35:50, 10:25] = (205, 32, 40)
    # Anti-aliased edge pixel with green spill
    rgb[40, 40] = (40, 95, 38)

    rgba = gs.chroma_key_despill_rgba(rgb)
    assert rgba.shape == (h, w, 4)
    # Pure green keyed to alpha=0
    assert rgba[2, 2, 3] == 0
    # Pure white, pale yellow, crimson stay fully opaque
    assert rgba[15, 15, 3] == 255
    assert rgba[15, 42, 3] == 255
    assert rgba[42, 15, 3] == 255
    # Despill clamps green excess on edge pixels
    assert rgba[40, 40, 1] < 95


def test_interpolate_dropped_frames_linear_blend():
    f0 = np.full((8, 8, 3), 0, dtype=np.uint8)
    f1 = np.full((8, 8, 3), 255, dtype=np.uint8)  # blink glitch
    f2 = np.full((8, 8, 3), 100, dtype=np.uint8)
    fixed = gs.interpolate_dropped_frames([f0, f1, f2], {1})
    assert int(fixed[1][0, 0, 0]) == 50


def test_angle_curve_720_whip_never_zero_and_peaks_at_back():
    # At t=0.25 (180° back) and t=0.75 (540° back), velocity peaks at 1.0
    deg_180, vel_180 = gs.angle_curve_720_whip(0.25)
    deg_360, vel_360 = gs.angle_curve_720_whip(0.50)
    deg_540, vel_540 = gs.angle_curve_720_whip(0.75)

    assert abs(deg_180 - 180.0) < 1e-3
    assert abs(deg_360 - 360.0) < 1e-3
    assert abs(deg_540 - 540.0) < 1e-3
    assert vel_180 > 0.99
    assert vel_540 > 0.99
    assert vel_360 < 0.01

    # Verify strictly monotonic progression (velocity never stops at 0°/s!)
    ts = np.linspace(0.0, 0.99, 200)
    degs = [gs.angle_curve_720_whip(float(t))[0] for t in ts]
    diffs = np.diff(degs)
    assert np.all(diffs > 0.5)


def test_greenscreen_selftest_end_to_end(tmp_path: Path):
    res = gs.run_self_test(tmp_path)
    assert res["ok"] is True
    assert res["bg_alpha_mean"] == 0.0
    assert res["white_alpha"] == 255
    assert res["yellow_alpha"] == 255
    assert res["sole_alpha"] == 255
    assert Path(res["qa_image"]).exists()


def test_extract_and_swap_compose_roundtrip(tmp_path: Path):
    # Create two tiny synthetic 12-frame chroma-green MP4 clips
    bank_dirs = []
    for idx, color in enumerate(["red", "gold"]):
        vid = tmp_path / f"gs_{idx}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=#00B140:s=160x160:d=0.5:r=24",
                "-vf", f"drawbox=x=50:y=40:w=60:h=80:color={color}:t=fill",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(vid),
            ],
            check=True,
        )
        bdir = tmp_path / f"bank_{idx}"
        manifest = gs.extract_bank(vid, bdir, degrees=36, save_all_degrees=True)
        assert manifest["saved_pngs"] == 36
        assert (bdir / "deg_000.png").exists()
        assert (bdir / "manifest.json").exists()
        bank_dirs.append(bdir)

    out_mp4 = tmp_path / "swap_out.mp4"
    res = gs.compose_swap_reel(bank_dirs, out_mp4, fps=12, beat_sec=0.5, bg_hex="#1A1216")
    assert res["ok"] is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 500


def test_compose_rejects_bad_hex(tmp_path: Path):
    bdir = tmp_path / "bank"
    bdir.mkdir()
    (bdir / "manifest.json").write_text(json.dumps({"width": 32, "height": 32}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid hex color"):
        gs.compose_swap_reel([bdir], tmp_path / "bad.mp4", bg_hex="not-a-color")


def test_director_prompt_core_skill_and_traps_valid():
    skill_dir = REPO_ROOT / "skills" / "director-prompt-core"
    assert (skill_dir / "SKILL.md").exists()
    assert (skill_dir / "references" / "LICENSE").exists()

    traps = json.loads((skill_dir / "references" / "direction-traps.json").read_text(encoding="utf-8"))
    assert "traps" in traps
    assert "orbital_negative_traps" in traps
    assert "orbital_positive_locks" in traps
    assert "turntable" in traps["orbital_negative_traps"]["en"]
    assert "camera_and_floor" in traps["orbital_positive_locks"]
    assert "gaze_lock" in traps["orbital_positive_locks"]
    assert "seam_hide" in traps["orbital_positive_locks"]


def test_motion_title_card_cli_help_lists_swatch_sweep():
    out = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "tools" / "motion_title_card.py"), "--help"],
        text=True,
    )
    assert "swatch-sweep" in out
    assert "mask-reveal" in out
    assert "impact-slam" in out
    assert "--no-alive-drift" in out
