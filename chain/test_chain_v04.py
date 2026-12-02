#!/usr/bin/env python3
"""
MotionLock v0.4 — Automated Unit + FFmpeg + Hardening + CLI + Live Stdio MCP Tests (MIT)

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

from chain.backends import GFlowBackend
from chain.ffmpeg_utils import (
    extract_first_frame,
    extract_last_frame,
    make_contact_sheet,
    measure_seam_mae,
    probe_video,
    stitch_chain,
)
from chain.runner import run_story_chain


def _make_synthetic_clip(
    path: Path,
    color: str,
    duration: float = 1.0,
    fps: int = 24,
    with_audio: bool = True,
    audio_pad: float = 0.0,
) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={fps}:d={duration}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration + audio_pad}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    else:
        cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


class _MockGFlowBackend:
    """Deterministic local mock backend verifying runner calls, budget caps, and cache invalidation without spending credits."""

    def __init__(self, colors: list[str]):
        self.colors = colors
        self.calls: list[dict] = []

    def render_anchor(self, whitebox_mp4, prompt, out_mp4, ref_images=(), max_credits=None):
        idx = len(self.calls)
        self.calls.append({"op": "anchor", "prompt": prompt, "max_credits": max_credits, "out_mp4": out_mp4})
        _make_synthetic_clip(Path(out_mp4), self.colors[idx % len(self.colors)], duration=1.0, with_audio=True)
        return str(Path(out_mp4).resolve())

    def extend_from_last_frame(self, last_frame_png, prompt, out_mp4, duration=8, end_frame_png=None, max_credits=None):
        idx = len(self.calls)
        self.calls.append({
            "op": "extend",
            "prompt": prompt,
            "last_frame_png": last_frame_png,
            "end_frame_png": end_frame_png,
            "max_credits": max_credits,
            "out_mp4": out_mp4,
        })
        _make_synthetic_clip(Path(out_mp4), self.colors[idx % len(self.colors)], duration=1.0, with_audio=True)
        return str(Path(out_mp4).resolve())


def test_ffmpeg_utils_and_seam_mae() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Matching seam: red -> red (audio outlasts video by 0.15s like Google Flow!)
        r1, r2, b1 = tmp / "r1.mp4", tmp / "r2.mp4", tmp / "b1.mp4"
        _make_synthetic_clip(r1, "red", duration=1.0, with_audio=True, audio_pad=0.15)
        _make_synthetic_clip(r2, "red", duration=1.0, with_audio=False)
        _make_synthetic_clip(b1, "blue", duration=1.0, with_audio=True)

        # Last-frame extraction MUST succeed even when audio outlasts video
        lf = Path(extract_last_frame(r1, tmp / "r1_last.png"))
        ff_same = Path(extract_first_frame(r2, tmp / "r2_first.png"))
        ff_diff = Path(extract_first_frame(b1, tmp / "b1_first.png"))
        assert lf.exists() and lf.stat().st_size > 100

        mae_same = measure_seam_mae(lf, ff_same)
        mae_diff = measure_seam_mae(lf, ff_diff)
        assert mae_same < 5.0, f"Expected near-zero MAE on identical color seam, got {mae_same}"
        assert mae_diff > 80.0, f"Expected high MAE on red->blue seam, got {mae_diff}"

        # Stitch under auto mode: r1->r2 should drop dup frame (no warning); r2->b1 should KEEP frame 0 + warn!
        stitched = tmp / "stitched.mp4"
        meta = stitch_chain([r1, r2, b1], stitched, fps=24, width=640, height=360, drop_join_duplicate="auto")
        assert meta["width"] == 640 and meta["height"] == 360 and meta["has_audio"] is True
        assert len(meta["seams"]) == 2
        assert meta["seams"][0]["dropped_dup_frame"] is True and meta["seams"][0]["seam_warning"] is False
        assert meta["seams"][1]["dropped_dup_frame"] is False and meta["seams"][1]["seam_warning"] is True

        # 5-segment A/V sync test: audio MUST stay locked to video duration (zero cumulative acrossfade drift!)
        five_segs = []
        for k in range(5):
            sp = tmp / f"sync_{k}.mp4"
            _make_synthetic_clip(sp, "teal", duration=1.0, with_audio=True)
            five_segs.append(sp)
        sync_out = tmp / "sync_5.mp4"
        sync_meta = stitch_chain(five_segs, sync_out, fps=24, width=320, height=180, drop_join_duplicate="auto")
        av_drift = abs(sync_meta["duration"] - sync_meta["audio_duration"])
        assert av_drift < 0.05, f"5-segment A/V sync drifted: video={sync_meta['duration']}s vs audio={sync_meta['audio_duration']}s"
        print(f"✅ FFmpeg audio-pad tail-frame + seam MAE + 5-seg A/V sync PASS (same={mae_same}, diff={mae_diff}, av_drift={av_drift:.3f}s)")


def test_budget_cap_fingerprint_cache_and_path_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wb = tmp / "wb.mp4"
        _make_synthetic_clip(wb, "navy", duration=1.0, with_audio=False)
        out_dir = tmp / "out"

        # 1. Path traversal MUST be rejected
        bad_manifest = {
            "name": "ok",
            "backend": "gflow",
            "acts": [{"id": "../escape", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "hi"}],
        }
        try:
            run_story_chain(bad_manifest, out_dir, dry_run=True)
            raise AssertionError("Path traversal in act_id should have failed")
        except ValueError as e:
            assert "Unsafe" in str(e)

        # 2. dry_run MUST reject invalid act_type and missing files
        missing_manifest = {
            "name": "ok",
            "backend": "gflow",
            "acts": [{"id": "act1", "type": "anchor", "whitebox_mp4": str(tmp / "nope.mp4"), "prompt": "hi"}],
        }
        try:
            run_story_chain(missing_manifest, out_dir, dry_run=True)
            raise AssertionError("Missing whitebox_mp4 should have failed in dry_run")
        except FileNotFoundError:
            pass

        # 3. True total budget cap + fingerprint cache hit + invalidation on prompt edit
        manifest = {
            "name": "budget_test",
            "backend": "gflow",
            "max_total_credits": 100,
            "max_credits_per_act": 60,
            "fps": 24,
            "width": 320,
            "height": 180,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "Act 1 v1"},
                {"id": "act2", "type": "extend", "prompt": "Act 2 v1"},
            ],
        }
        mock1 = _MockGFlowBackend(["navy", "navy"])
        res1 = run_story_chain(manifest, out_dir, backend_override=mock1)
        assert len(mock1.calls) == 2
        # Act 1 gets 60, Act 2 gets remaining 40 -> total strictly capped at 100!
        assert mock1.calls[0]["max_credits"] == 60
        assert mock1.calls[1]["max_credits"] == 40
        assert res1["budget"]["committed_budget_cap"] == 100

        # Re-run unchanged -> BOTH acts skipped via fingerprint match (0 calls!)
        mock2 = _MockGFlowBackend(["green", "green"])
        res2 = run_story_chain(manifest, out_dir, backend_override=mock2)
        assert len(mock2.calls) == 0
        assert all(a["skipped"] is True for a in res2["acts"])

        # Edit ONLY act2 prompt -> act1 stays cached, act2 automatically invalidated & re-run!
        manifest["acts"][1]["prompt"] = "Act 2 v2 edited"
        mock3 = _MockGFlowBackend(["crimson"])
        res3 = run_story_chain(manifest, out_dir, backend_override=mock3)
        assert res3["acts"][0]["skipped"] is True
        assert res3["acts"][1]["skipped"] is False
        assert len(mock3.calls) == 1 and mock3.calls[0]["op"] == "extend"

        # Edit ONLY act1 prompt in a 3-act chain -> act1, act2, AND act3 MUST all cascade-invalidate!
        m3 = {
            "name": "cascade_test",
            "backend": "gflow",
            "max_total_credits": 180,
            "max_credits_per_act": 60,
            "fps": 24,
            "width": 320,
            "height": 180,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1 v1"},
                {"id": "act2", "type": "extend", "prompt": "A2 v1"},
                {"id": "act3", "type": "extend", "prompt": "A3 v1"},
            ],
        }
        c_dir = tmp / "cascade_out"
        run_story_chain(m3, c_dir, backend_override=_MockGFlowBackend(["navy", "navy", "navy"]))
        # Change act1 prompt & output color -> act1 lastframe bytes change -> act2 & act3 MUST both re-run!
        m3["acts"][0]["prompt"] = "A1 v2 changed"
        mock_casc = _MockGFlowBackend(["yellow", "purple", "white"])
        res_casc = run_story_chain(m3, c_dir, backend_override=mock_casc)
        assert len(mock_casc.calls) == 3, f"Expected cascading invalidation of all 3 acts, got {len(mock_casc.calls)}"
        assert all(a["skipped"] is False for a in res_casc["acts"])

        # 4. GFlowBackend CLI arg-builder verification (including --end-frame and --max-credits)
        be = GFlowBackend(model="omni-1.2", max_credits=90, project_name="TestProj")
        ext_args = be.build_extend_args(str(wb), "jump", str(tmp / "o.mp4"), duration=8, end_frame_png=str(wb), max_credits=45)
        assert "--end-frame" in ext_args and "--max-credits" in ext_args and "45" in ext_args
        assert "--resolution" not in ext_args  # omni-1.2 i2v omits --resolution
        print("✅ Total budget cap + fingerprint cache invalidation + path guards + GFlowBackend args PASS")


def test_cli_and_live_mcp_stdio() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c1, c2 = tmp / "a.mp4", tmp / "b.mp4"
        _make_synthetic_clip(c1, "teal", duration=1.0, with_audio=True)
        _make_synthetic_clip(c2, "teal", duration=1.0, with_audio=True)

        p_cfg = subprocess.run(
            [sys.executable, "-m", "chain.cli", "mcp-config"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
        )
        assert "motionlock-chain" in json.loads(p_cfg.stdout)["mcpServers"]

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
        assert len(by_id[2]["result"]["tools"]) == 6
        assert by_id[3]["result"]["isError"] is False and Path(tmp / "mcp_last.png").exists()
        assert by_id[4]["result"]["isError"] is False and Path(tmp / "mcp_sheet.png").exists()
        stitched_res = json.loads(by_id[5]["result"]["content"][0]["text"])
        assert stitched_res["seams"][0]["dropped_dup_frame"] is True
        print("✅ CLI subprocess + live MCP stdio JSON-RPC 2.0 (with seam report) PASS")


if __name__ == "__main__":
    test_ffmpeg_utils_and_seam_mae()
    test_budget_cap_fingerprint_cache_and_path_guards()
    test_cli_and_live_mcp_stdio()
    print("\n🎉 All MotionLock v0.4 hardened tests PASSED!")
