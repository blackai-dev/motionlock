#!/usr/bin/env python3
"""
MotionLock v0.4 — Automated Unit + Transactional Safety + FFmpeg + CLI + Live Stdio MCP Tests (MIT)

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
    measure_seam_mae,
    probe_video,
    stitch_chain,
)
from chain.runner import compute_act_fingerprint, run_story_chain


def _make_synthetic_clip(
    path: Path,
    color: str,
    duration: float = 1.0,
    fps: int = 24,
    with_audio: bool = True,
    audio_pad: float = 0.0,
    audio_delay_sec: float = 0.0,
) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={fps}:d={duration}",
    ]
    if with_audio:
        if audio_delay_sec > 0:
            cmd += ["-itsoffset", str(audio_delay_sec)]
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=880:sample_rate=48000:duration={duration + audio_pad}"]
        cmd += ["-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    else:
        cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


class _MockGFlowBackend:
    """Deterministic local mock backend verifying calls, budgets, atomic temp writes, and cache invalidation."""

    def __init__(self, colors: list[str], fail_on_call: int | None = None, write_corrupt_before_fail: bool = False):
        self.colors = colors
        self.fail_on_call = fail_on_call
        self.write_corrupt_before_fail = write_corrupt_before_fail
        self.calls: list[dict] = []

    def _emit(self, out_mp4: str, idx: int) -> str:
        if self.fail_on_call is not None and idx == self.fail_on_call:
            if self.write_corrupt_before_fail:
                Path(out_mp4).write_bytes(b"corrupt-partial-bytes" * 200)
            raise RuntimeError("Simulated timeout after submit (unknown charge)")
        _make_synthetic_clip(Path(out_mp4), self.colors[idx % len(self.colors)], duration=1.0, with_audio=True)
        return str(Path(out_mp4).resolve())

    def render_anchor(self, whitebox_mp4, prompt, out_mp4, ref_images=(), max_credits=None):
        idx = len(self.calls)
        self.calls.append({"op": "anchor", "prompt": prompt, "max_credits": max_credits, "out_mp4": out_mp4})
        return self._emit(out_mp4, idx)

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
        return self._emit(out_mp4, idx)


def test_ffmpeg_seam_av_sync_and_offset() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        r1, r2, b1 = tmp / "r1.mp4", tmp / "r2.mp4", tmp / "b1.mp4"
        _make_synthetic_clip(r1, "red", duration=1.0, with_audio=True, audio_pad=0.15)
        _make_synthetic_clip(r2, "red", duration=1.0, with_audio=False)
        _make_synthetic_clip(b1, "blue", duration=1.0, with_audio=True)

        lf = Path(extract_last_frame(r1, tmp / "r1_last.png"))
        ff_same = Path(extract_first_frame(r2, tmp / "r2_first.png"))
        ff_diff = Path(extract_first_frame(b1, tmp / "b1_first.png"))
        mae_same = measure_seam_mae(lf, ff_same)
        mae_diff = measure_seam_mae(lf, ff_diff)
        assert mae_same < 5.0 and mae_diff > 80.0

        meta = stitch_chain([r1, r2, b1], tmp / "stitched.mp4", fps=24, width=640, height=360, drop_join_duplicate="auto")
        assert meta["seams"][0]["dropped_dup_frame"] is True and meta["seams"][0]["seam_warning"] is False
        assert meta["seams"][1]["dropped_dup_frame"] is False and meta["seams"][1]["seam_warning"] is True

        # 5-segment A/V sync test: 0 cumulative drift
        five = []
        for k in range(5):
            sp = tmp / f"sync_{k}.mp4"
            _make_synthetic_clip(sp, "teal", duration=1.0, with_audio=True)
            five.append(sp)
        s5 = stitch_chain(five, tmp / "sync_5.mp4", fps=24, width=320, height=180, drop_join_duplicate="auto")
        assert abs(s5["duration"] - s5["audio_duration"]) < 0.05

        # P1 #5: Preserve positive audio start_time offset (~0.20s delay must remain silent at start, not jump early!)
        delayed1, delayed2 = tmp / "del1.mp4", tmp / "del2.mp4"
        _make_synthetic_clip(delayed1, "navy", duration=1.0, with_audio=True, audio_delay_sec=0.20)
        _make_synthetic_clip(delayed2, "navy", duration=1.0, with_audio=True)
        d1_info = probe_video(delayed1)
        assert d1_info["audio_start_time"] - d1_info["video_start_time"] >= 0.15
        del_out = tmp / "del_stitched.mp4"
        stitch_chain([delayed1, delayed2], del_out, fps=24, width=320, height=180, drop_join_duplicate="auto", loudnorm=False)
        sd = subprocess.run(
            ["ffmpeg", "-i", str(del_out), "-af", "silencedetect=noise=-40dB:d=0.10", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        ).stderr
        assert "silence_end:" in sd, f"Expected preserved initial silence delay (~0.20s), stderr:\n{sd}"
        # Extract first silence_end and verify it's around ~0.18-0.25s (NOT shifted to 0.0s!)
        first_end = float(sd.split("silence_end:")[1].split()[0])
        assert 0.14 <= first_end <= 0.30, f"Audio start offset not preserved cleanly: silence_end={first_end}s"
        print(f"✅ FFmpeg seam MAE + 5-seg A/V sync + 0.20s audio-offset preservation PASS (silence_end={first_end:.3f}s)")


def test_transactional_budget_cache_legacy_and_seam_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wb = tmp / "wb.mp4"
        _make_synthetic_clip(wb, "navy", duration=1.0, with_audio=False)

        # P1 #2: Invalid Act 2 duration MUST fail upfront BEFORE Act 1 ever runs
        bad_dur = {
            "name": "bad_dur",
            "backend": "gflow",
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1"},
                {"id": "act2", "type": "extend", "duration": 99, "prompt": "A2"},
            ],
        }
        mock_never = _MockGFlowBackend(["navy"])
        try:
            run_story_chain(bad_dur, tmp / "bad_dur_out", backend_override=mock_never)
            raise AssertionError("Invalid act2 duration should fail upfront")
        except ValueError:
            assert len(mock_never.calls) == 0

        # P1 #1: Persistent budget ledger across retries (simulated timeout keeps reservation!)
        bud_dir = tmp / "bud_out"
        m_bud = {
            "name": "bud",
            "backend": "gflow",
            "max_total_credits": 100,
            "max_credits_per_act": 60,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1"},
                {"id": "act2", "type": "extend", "prompt": "A2"},
            ],
        }
        mock_fail = _MockGFlowBackend(["navy"], fail_on_call=0)
        try:
            run_story_chain(m_bud, bud_dir, backend_override=mock_fail)
            raise AssertionError("Expected timeout failure on call 0")
        except RuntimeError:
            pass
        assert mock_fail.calls[0]["max_credits"] == 60
        # Retry: ledger already reserved 60 -> Act 1 retry gets ONLY 40, then Act 2 blocked (budget exhausted at 100!)
        mock_retry = _MockGFlowBackend(["navy", "navy"])
        try:
            run_story_chain(m_bud, bud_dir, backend_override=mock_retry)
            raise AssertionError("Expected budget exhaustion before Act 2")
        except ValueError as e:
            assert "exhausted" in str(e).lower()
            assert len(mock_retry.calls) == 1 and mock_retry.calls[0]["max_credits"] == 40
            # Total allowed across retries: 60 + 40 = 100 (NEVER 160!)

        # P1 #3: Legacy unfingerprinted MP4 guard (refuses silent overwrite!)
        leg_dir = tmp / "leg_out"
        leg_dir.mkdir()
        _make_synthetic_clip(leg_dir / "act1.mp4", "navy", duration=1.0, with_audio=True)
        m_leg = {
            "name": "leg",
            "backend": "gflow",
            "max_total_credits": 120,
            "acts": [{"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1"}],
        }
        mock_leg = _MockGFlowBackend(["red"])
        try:
            run_story_chain(m_leg, leg_dir, backend_override=mock_leg)
            raise AssertionError("Expected legacy MP4 guard error")
        except RuntimeError as e:
            assert "Legacy unfingerprinted" in str(e) and len(mock_leg.calls) == 0
        # With adopt_legacy=True -> keeps legacy clip cleanly with 0 backend calls!
        res_leg = run_story_chain(m_leg, leg_dir, adopt_legacy=True, backend_override=mock_leg)
        assert len(mock_leg.calls) == 0 and res_leg["acts"][0]["skipped"] is True

        # P1 #4: Atomic temp-file write on failed --force MUST preserve prior valid MP4 + meta
        orig_bytes = (leg_dir / "act1.mp4").read_bytes()
        mock_corrupt = _MockGFlowBackend(["red"], fail_on_call=0, write_corrupt_before_fail=True)
        try:
            run_story_chain(m_leg, leg_dir, force=True, backend_override=mock_corrupt)
            raise AssertionError("Expected simulated failure")
        except RuntimeError:
            pass
        assert (leg_dir / "act1.mp4").read_bytes() == orig_bytes
        assert not (leg_dir / "act1.tmp.mp4").exists()

        # P1 #2: Cascading dry-run prediction when Act 1 prompt changes
        dry_dir = tmp / "dry_casc"
        m_dry = {
            "name": "dry_casc",
            "backend": "gflow",
            "max_total_credits": 200,
            "max_credits_per_act": 60,
            "scene_geometry": "Wide flat bridge running LEFT-TO-RIGHT parallel to camera",
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1 v1"},
                {"id": "act2", "type": "extend", "prompt": "A2 v1"},
            ],
        }
        mock_ok = _MockGFlowBackend(["navy", "navy"])
        run_story_chain(m_dry, dry_dir, backend_override=mock_ok)
        assert "SCENE GEOMETRY LOCK:" in mock_ok.calls[0]["prompt"]
        assert "SCENE GEOMETRY LOCK:" in mock_ok.calls[1]["prompt"]
        # Now edit Act 1 prompt -> dry_run MUST predict BOTH act1 AND act2 regenerate (120 additional credits)!
        m_dry["acts"][0]["prompt"] = "A1 v2 edited"
        dry_pred = run_story_chain(m_dry, dry_dir, dry_run=True)
        assert dry_pred["acts"][0]["would_skip_cached"] is False
        assert dry_pred["acts"][1]["would_skip_cached"] is False
        assert dry_pred["acts"][1]["cascaded_invalidation"] is True

        # P2 #6: Immediate per-act seam gate halts after Act 2 (red -> blue) BEFORE dispatching Act 3!
        seam_dir = tmp / "seam_gate"
        m_seam = {
            "name": "seam_gate",
            "backend": "gflow",
            "max_total_credits": 180,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "A1"},
                {"id": "act2", "type": "extend", "prompt": "A2"},
                {"id": "act3", "type": "extend", "prompt": "A3"},
            ],
        }
        mock_seam = _MockGFlowBackend(["red", "blue", "green"])
        try:
            run_story_chain(m_seam, seam_dir, fail_on_seam_warning=True, backend_override=mock_seam)
            raise AssertionError("Expected per-act seam gate to halt before Act 3")
        except RuntimeError as e:
            assert "seam gate halted" in str(e).lower()
            assert len(mock_seam.calls) == 2  # Act 3 NEVER dispatched!

        # P2 #7: Muse hero_ref_png MUST be hashed into fingerprint
        h1, h2 = tmp / "hero1.png", tmp / "hero2.png"
        h1.write_bytes(b"PNG_DATA_ONE")
        h2.write_bytes(b"PNG_DATA_TWO")
        sb = tmp / "sb.png"
        sb.write_bytes(b"STORYBOARD")
        fp1 = compute_act_fingerprint({"backend": "muse"}, {"storyboard_png": str(sb), "hero_ref_png": str(h1), "prompt": "go"}, "muse", "anchor", None)
        fp2 = compute_act_fingerprint({"backend": "muse"}, {"storyboard_png": str(sb), "hero_ref_png": str(h2), "prompt": "go"}, "muse", "anchor", None)
        assert fp1 != fp2

        # Path traversal guard + GFlowBackend CLI args
        try:
            run_story_chain({"name": "x", "backend": "gflow", "acts": [{"id": "../evil", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "x"}]}, tmp / "ev", dry_run=True)
            raise AssertionError("Path traversal must fail")
        except ValueError:
            pass
        be = GFlowBackend(model="omni-1.2", max_credits=90, project_name="P")
        assert "--end-frame" in be.build_extend_args(str(wb), "j", str(tmp / "o.mp4"), duration=8, end_frame_png=str(wb), max_credits=45)
        print("✅ All 7 P1/P2 transactional safety + budget ledger + atomic cache + seam gate + hero_ref tests PASS")


def test_cli_and_live_mcp_stdio() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c1, c2 = tmp / "a.mp4", tmp / "b.mp4"
        _make_synthetic_clip(c1, "red", duration=1.0, with_audio=True)
        _make_synthetic_clip(c2, "blue", duration=1.0, with_audio=True)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            # P2 #6: MCP default drop_join_duplicate MUST be 'auto' -> mismatched red->blue keeps frame 0 & warns!
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "motionlock_stitch_chain", "arguments": {"segment_paths": [str(c1), str(c2)], "out_mp4": str(tmp / "mcp_stitched.mp4"), "width": 320, "height": 180}}},
        ]
        stdin_blob = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "chain.mcp_server"],
            cwd=str(REPO_ROOT), input=stdin_blob, capture_output=True, text=True, check=True,
        )
        by_id = {r["id"]: r for r in (json.loads(l) for l in proc.stdout.strip().splitlines() if l.strip()) if "id" in r}
        stitched = json.loads(by_id[3]["result"]["content"][0]["text"])
        assert stitched["seams"][0]["dropped_dup_frame"] is False and stitched["seams"][0]["seam_warning"] is True
        print("✅ Live MCP stdio JSON-RPC 2.0 (consistent auto seam protection) PASS")


if __name__ == "__main__":
    test_ffmpeg_seam_av_sync_and_offset()
    test_transactional_budget_cache_legacy_and_seam_gate()
    test_cli_and_live_mcp_stdio()
    print("\n🎉 All MotionLock v0.4 transactional & regression tests PASSED!")
