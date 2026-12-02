#!/usr/bin/env python3
"""
MotionLock v0.4 — Automated Unit + FFmpeg + CLI + Live Stdio MCP Protocol Tests (MIT)

Run:
  python3 chain/test_chain_v04.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from chain.ffmpeg_utils import extract_last_frame, make_contact_sheet, probe_video, stitch_chain
from chain.runner import run_story_chain


def _make_synthetic_clip(path: Path, color: str, duration: float = 1.0, fps: int = 24, with_audio: bool = True) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={fps}:d={duration}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)]
    else:
        cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


def test_ffmpeg_utils_and_stitch() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c1, c2, c3 = tmp / "seg1.mp4", tmp / "seg2.mp4", tmp / "seg3.mp4"
        _make_synthetic_clip(c1, "red", duration=1.0, with_audio=True)
        _make_synthetic_clip(c2, "blue", duration=1.0, with_audio=False)  # mixed muted segment!
        _make_synthetic_clip(c3, "green", duration=1.0, with_audio=True)

        info1 = probe_video(c1)
        assert info1["width"] == 320 and info1["height"] == 180 and info1["has_audio"] is True
        assert probe_video(c2)["has_audio"] is False

        lf = Path(extract_last_frame(c1, tmp / "seg1_last.png"))
        assert lf.exists() and lf.stat().st_size > 100

        sh = Path(make_contact_sheet(c1, tmp / "seg1_sheet.png", cols=3, rows=2, tile_width=160))
        assert sh.exists() and sh.stat().st_size > 200

        stitched = tmp / "stitched.mp4"
        meta = stitch_chain([c1, c2, c3], stitched, fps=24, width=640, height=360, drop_join_duplicate=True)
        assert meta["width"] == 640 and meta["height"] == 360 and meta["has_audio"] is True
        # 24 + 23 + 23 = 70 frames (~2.92s)
        assert 66 <= meta["nb_frames"] <= 74, f"Unexpected stitched frames: {meta}"
        print(f"✅ FFmpeg utils + mixed-audio stitch PASS (frames={meta['nb_frames']}, dur={meta['duration']}s)")


def test_runner_resume_and_dry_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out_dir = tmp / "run_out"
        out_dir.mkdir()
        # Pre-seed act1.mp4 and act2.mp4 to verify checkpoint/resume skips backend calls completely
        _make_synthetic_clip(out_dir / "act1.mp4", "navy", duration=1.0, with_audio=True)
        _make_synthetic_clip(out_dir / "act2.mp4", "crimson", duration=1.0, with_audio=True)

        manifest = {
            "name": "test_chain",
            "backend": "gflow",
            "fps": 24,
            "width": 320,
            "height": 180,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": "/unused.mp4", "prompt": "Act 1 prompt"},
                {"id": "act2", "type": "extend", "prompt": "Act 2 prompt"},
            ],
        }
        dry = run_story_chain(manifest, tmp / "dry_out", dry_run=True)
        assert dry["status"] == "dry_run" and len(dry["acts"]) == 2

        res = run_story_chain(manifest, out_dir, force=False, dry_run=False)
        assert res["status"] == "ok"
        assert all(a["skipped"] is True for a in res["acts"])
        assert Path(res["final_mp4"]).exists()
        assert Path(res["final_sheet_png"]).exists()
        assert Path(res["report_json"]).exists()
        assert Path(out_dir / "act1_lastframe.png").exists()
        print(f"✅ Runner dry-run + checkpoint/resume + report PASS ({res['final_meta']['duration']}s)")


def test_cli_and_live_mcp_stdio() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c1, c2 = tmp / "a.mp4", tmp / "b.mp4"
        _make_synthetic_clip(c1, "teal", duration=1.0, with_audio=True)
        _make_synthetic_clip(c2, "orange", duration=1.0, with_audio=True)

        # 1. CLI subprocess test
        p_cfg = subprocess.run(
            [sys.executable, "-m", "chain.cli", "mcp-config"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
        )
        cfg = json.loads(p_cfg.stdout)
        assert "motionlock-chain" in cfg["mcpServers"]

        p_st = subprocess.run(
            [sys.executable, "-m", "chain.cli", "stitch", str(c1), str(c2), "-o", str(tmp / "cli_out.mp4"), "--width", "320", "--height", "180"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
        )
        assert json.loads(p_st.stdout)["width"] == 320
        print("✅ CLI subprocess (mcp-config + stitch) PASS")

        # 2. Real stdio MCP JSON-RPC 2.0 protocol test
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "motionlock_extract_last_frame", "arguments": {"video_path": str(c1), "out_png": str(tmp / "mcp_last.png")}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "motionlock_make_contact_sheet", "arguments": {"video_path": str(c1), "out_png": str(tmp / "mcp_sheet.png"), "cols": 2, "rows": 2, "tile_width": 160}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "motionlock_stitch_chain", "arguments": {"segment_paths": [str(c1), str(c2)], "out_mp4": str(tmp / "mcp_stitched.mp4"), "width": 320, "height": 180}}},
        ]
        stdin_blob = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "chain.mcp_server"],
            cwd=str(REPO_ROOT), input=stdin_blob, capture_output=True, text=True, check=True,
        )
        responses = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        by_id = {r["id"]: r for r in responses if "id" in r}

        assert by_id[1]["result"]["serverInfo"]["name"] == "motionlock-chain"
        tool_names = [t["name"] for t in by_id[2]["result"]["tools"]]
        assert "motionlock_run_story_chain" in tool_names and len(tool_names) == 6
        assert by_id[3]["result"]["isError"] is False and Path(tmp / "mcp_last.png").exists()
        assert by_id[4]["result"]["isError"] is False and Path(tmp / "mcp_sheet.png").exists()
        assert by_id[5]["result"]["isError"] is False and Path(tmp / "mcp_stitched.mp4").exists()
        print(f"✅ Live MCP stdio JSON-RPC 2.0 test PASS ({len(tool_names)} tools verified over stdin/stdout)")


if __name__ == "__main__":
    test_ffmpeg_utils_and_stitch()
    test_runner_resume_and_dry_run()
    test_cli_and_live_mcp_stdio()
    print("\n🎉 All MotionLock v0.4 CLI + FFmpeg + MCP tests PASSED!")
