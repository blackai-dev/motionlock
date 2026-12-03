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
    measure_video_seam_mae,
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

        # Issue #10: measure_seam_mae must reject multi-frame videos/animations instead of
        # silently decoding every frame and returning a bogus MAE.
        for bad_pair in ((r1, r2), (lf, r2), (r1, ff_same)):
            try:
                measure_seam_mae(*bad_pair)
                raise AssertionError(f"Expected ValueError for multi-frame input {bad_pair}")
            except ValueError as e:
                assert "single-frame" in str(e).lower() or "multiple frames" in str(e).lower(), str(e)

        anim_gif = tmp / "anim.gif"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=s=160x90:r=10:d=0.3",
                "-frames:v", "3", str(anim_gif),
            ],
            check=True,
        )
        try:
            measure_seam_mae(anim_gif, ff_same)
            raise AssertionError("Expected ValueError for animated GIF input")
        except ValueError as e:
            assert "multiple frames" in str(e).lower(), str(e)

        # Invalid size strings must also fail fast before invoking ffmpeg
        for bad_size in ("", "0x90", "160x-1", "160x90,format=gray", "not_a_size"):
            try:
                measure_seam_mae(lf, ff_same, size=bad_size)
                raise AssertionError(f"Expected ValueError for invalid size {bad_size!r}")
            except ValueError:
                pass

        # Dedicated video helper matches extracted PNG seam MAE (even when clip changes color mid-way)
        r_to_b = tmp / "r_to_b.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=red:s=320x180:r=24:d=0.5",
                "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=24:d=0.5",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(r_to_b),
            ],
            check=True,
        )
        r_to_b_last = Path(extract_last_frame(r_to_b, tmp / "r_to_b_last.png"))
        expected_v_mae = measure_seam_mae(r_to_b_last, ff_diff)
        actual_v_mae = measure_video_seam_mae(r_to_b, b1)
        assert actual_v_mae == expected_v_mae and actual_v_mae < 5.0
        assert measure_video_seam_mae(r1, b1) == mae_diff
        try:
            measure_video_seam_mae(r1, b1, size="bad")
            raise AssertionError("Expected ValueError for invalid size in measure_video_seam_mae")
        except ValueError:
            pass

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

        # Single-segment loudnorm=True must also preserve positive audio start_time offset and cap duration
        del_single_out = tmp / "del_single_stitched.mp4"
        del_single_meta = stitch_chain([delayed1], del_single_out, loudnorm=True)
        assert abs(del_single_meta["duration"] - del_single_meta["audio_duration"]) < 0.05
        sd_single = subprocess.run(
            ["ffmpeg", "-i", str(del_single_out), "-af", "silencedetect=noise=-40dB:d=0.10", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        ).stderr
        assert "silence_end:" in sd_single, f"Expected preserved single-seg initial silence delay (~0.20s), stderr:\n{sd_single}"
        single_end = float(sd_single.split("silence_end:")[1].split()[0])
        assert 0.14 <= single_end <= 0.30, f"Single-seg audio start offset not preserved cleanly: silence_end={single_end}s"
        print(f"✅ FFmpeg seam MAE + 5-seg A/V sync + 0.20s audio-offset preservation PASS (silence_end={first_end:.3f}s, single={single_end:.3f}s)")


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
        # Retry: ledger already reserved 60 -> preflight sees Act 2 can never be funded (60 + 40 + 0 left)
        # and halts BEFORE spending anything on Act 1 (0 backend calls). Total allowed never exceeds 100.
        mock_retry = _MockGFlowBackend(["navy", "navy"])
        try:
            run_story_chain(m_bud, bud_dir, backend_override=mock_retry)
            raise AssertionError("Expected budget exhaustion in preflight")
        except ValueError as e:
            assert "exhausted" in str(e).lower()
            assert len(mock_retry.calls) == 0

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


def _raises(exc_type, fn, needle: str = "") -> None:
    try:
        fn()
    except exc_type as e:
        assert needle.lower() in str(e).lower(), str(e)
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def test_residual_boundary_regressions() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wb = tmp / "wb.mp4"
        _make_synthetic_clip(wb, "navy", duration=1.0, with_audio=False)
        png = tmp / "f.png"
        extract_last_frame(wb, png)

        def anchor(i="act1", **kw):
            return {"id": i, "type": "anchor", "whitebox_mp4": str(wb), "prompt": i, **kw}

        def extend(i, **kw):
            return {"id": i, "type": "extend", "prompt": i, **kw}

        # R1: corrupt ledger fails closed (no budget reset, 0 calls)
        d = tmp / "r1"
        d.mkdir()
        (d / "budget_ledger.json").write_text("{not json", encoding="utf-8")
        m = {"name": "r1", "backend": "gflow", "max_total_credits": 100, "acts": [anchor()]}
        mk = _MockGFlowBackend(["navy"])
        _raises(RuntimeError, lambda: run_story_chain(m, d, backend_override=mk), "ledger")
        assert len(mk.calls) == 0

        # R2: legacy MP4 on act2 halts BEFORE act1 is dispatched
        d = tmp / "r2"
        d.mkdir()
        _make_synthetic_clip(d / "act2.mp4", "navy", duration=1.0)
        m = {"name": "r2", "backend": "gflow", "max_total_credits": 200, "acts": [anchor(), extend("act2")]}
        mk = _MockGFlowBackend(["navy", "navy"])
        _raises(RuntimeError, lambda: run_story_chain(m, d, backend_override=mk), "legacy")
        assert len(mk.calls) == 0

        # R3: mixed explicit/implicit per-act caps exceeding total are rejected up front
        m = {"name": "r3", "backend": "gflow", "max_total_credits": 100,
             "acts": [anchor(max_credits=100), extend("act2")]}
        mk = _MockGFlowBackend(["navy", "navy"])
        _raises(ValueError, lambda: run_story_chain(m, tmp / "r3", backend_override=mk), "exhausted")
        assert len(mk.calls) == 0

        # R4: missing manifest.initial_frame rejected up front; nothing reserved in ledger
        m = {"name": "r4", "backend": "gflow", "initial_frame": str(tmp / "nope.png"),
             "acts": [extend("act1")]}
        mk = _MockGFlowBackend(["navy"])
        _raises(FileNotFoundError, lambda: run_story_chain(m, tmp / "r4", backend_override=mk))
        assert len(mk.calls) == 0 and not (tmp / "r4" / "budget_ledger.json").exists()

        # R5: gflow anchor using initial_frame gets the same duration validation
        m = {"name": "r5", "backend": "gflow",
             "acts": [{"id": "act1", "type": "anchor", "initial_frame": str(png), "duration": 99, "prompt": "x"}]}
        _raises(ValueError, lambda: run_story_chain(m, tmp / "r5", dry_run=True), "duration")

        # R6: reused (cached) act must reset the cascade flag -> act3 is NOT falsely invalidated
        d = tmp / "r6"
        acts = [anchor("a1"), {"id": "a2", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "a2 v1"}, extend("a3")]
        m = {"name": "r6", "backend": "gflow", "max_total_credits": 1200, "max_credits_per_act": 100, "acts": acts}
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=_MockGFlowBackend(["navy"]))
        acts[0]["prompt"] = "a1 v2"  # only a1 changes; a2 (whitebox anchor) reused; a3 follows a2's tail
        plan = run_story_chain(m, d, dry_run=True)
        assert [a["would_skip_cached"] for a in plan["acts"]] == [False, True, True], plan["acts"]
        assert plan["acts"][2]["cascaded_invalidation"] is False

        # R7: --adopt-legacy must not poison cache when the act is regenerated by cascade and that regen fails
        d = tmp / "r7"
        d.mkdir()
        _make_synthetic_clip(d / "act2.mp4", "navy", duration=1.0)
        m = {"name": "r7", "backend": "gflow", "max_total_credits": 300, "acts": [anchor(), extend("act2")]}
        mk = _MockGFlowBackend(["navy", "navy"], fail_on_call=1)
        _raises(RuntimeError, lambda: run_story_chain(m, d, adopt_legacy=True, backend_override=mk), "simulated")
        assert not (d / "act2.meta.json").exists()
        mk2 = _MockGFlowBackend(["navy", "navy"])
        _raises(RuntimeError, lambda: run_story_chain(m, d, backend_override=mk2), "legacy")
        assert len(mk2.calls) == 0

        # R8: mid-chain whitebox anchor (intentional scene cut) must not trip the seam gate
        d = tmp / "r8"
        m = {"name": "r8", "backend": "gflow", "max_total_credits": 400,
             "acts": [anchor("a1"), {"id": "a2", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "cut"}]}
        mk = _MockGFlowBackend(["red", "blue"])
        res = run_story_chain(m, d, fail_on_seam_warning=True, backend_override=mk)
        assert len(mk.calls) == 2 and "seam_mae_rgb" not in res["acts"][1]

        # R9: seam gate defaults ON for gflow; --no / explicit False and manifest value are honoured
        def seam_run(name, manifest_extra, arg):
            mm = {"name": name, "backend": "gflow", "max_total_credits": 300,
                  "acts": [anchor(), extend("act2"), extend("act3")], **manifest_extra}
            b = _MockGFlowBackend(["red", "blue", "green"])
            try:
                run_story_chain(mm, tmp / name, fail_on_seam_warning=arg, backend_override=b)
            except RuntimeError as e:
                assert "seam gate halted" in str(e).lower()
            return len(b.calls)
        assert seam_run("r9a", {}, None) == 2
        assert seam_run("r9b", {"fail_on_seam_warning": False}, None) == 3
        assert seam_run("r9c", {"fail_on_seam_warning": True}, None) == 2
        assert seam_run("r9d", {}, False) == 3

        # R10: MCP schema must not carry a False default that would override the manifest
        from chain.mcp_server import TOOLS
        schema = next(t for t in TOOLS if t["name"] == "motionlock_run_story_chain")["inputSchema"]
        assert "default" not in schema["properties"]["fail_on_seam_warning"]
        print("✅ Residual boundary regressions R1-R10 PASS")


def test_independent_anchor_cache_and_dependency_preflight() -> None:
    """Issue #2: independent whitebox anchors must not hash the previous tail; preflight must match execution."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wb = tmp / "wb.mp4"
        _make_synthetic_clip(wb, "navy", duration=1.0, with_audio=False)

        def acts_def(a1_prompt="v1"):
            return [
                {"id": "a1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": a1_prompt},
                {"id": "a2", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "independent"},
                {"id": "a3", "type": "extend", "prompt": "follow a2"},
            ]

        # fingerprint unit: anchor ignores the previous tail, extend still hashes it
        t1, t2 = tmp / "t1.png", tmp / "t2.png"
        t1.write_bytes(b"TAIL_ONE")
        t2.write_bytes(b"TAIL_TWO")
        a = {"type": "anchor", "whitebox_mp4": str(wb), "prompt": "p"}
        e = {"type": "extend", "prompt": "p"}
        assert compute_act_fingerprint({}, a, "gflow", "anchor", str(t1)) == compute_act_fingerprint({}, a, "gflow", "anchor", str(t2))
        assert compute_act_fingerprint({}, e, "gflow", "extend", str(t1)) != compute_act_fingerprint({}, e, "gflow", "extend", str(t2))

        # I1: issue repro -- tight budget; a1 changes; execution must reuse a2 + a3 and make exactly one call
        d = tmp / "i1"
        m = {"name": "i1", "backend": "gflow", "max_total_credits": 400, "max_credits_per_act": 100,
             "width": 320, "height": 180, "acts": acts_def()}
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=_MockGFlowBackend(["navy"]))
        m["acts"] = acts_def("v2")
        plan = run_story_chain(m, d, dry_run=True)
        assert [x["would_skip_cached"] for x in plan["acts"]] == [False, True, True]
        mk = _MockGFlowBackend(["red"])
        res = run_story_chain(m, d, fail_on_seam_warning=False, backend_override=mk)
        assert len(mk.calls) == 1, mk.calls
        assert [x["skipped"] for x in res["acts"]] == [False, True, True]
        assert "input_last_frame" not in res["acts"][0] and "input_last_frame" not in res["acts"][1]

        # I2: legacy cache (fingerprint that included the tail) migrates only when every old input is unchanged
        d = tmp / "i2"
        m = {"name": "i2", "backend": "gflow", "max_total_credits": 1200, "max_credits_per_act": 100,
             "acts": acts_def()}
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=_MockGFlowBackend(["navy"]))
        a1_tail = str(d / "a1_lastframe.png")
        legacy = compute_act_fingerprint(m, m["acts"][1], "gflow", "anchor", a1_tail, _legacy_anchor_tail=True)
        meta_p = d / "a2.meta.json"
        meta = json.loads(meta_p.read_text())
        assert meta["fingerprint"] != legacy
        meta["fingerprint"] = legacy
        meta_p.write_text(json.dumps(meta))
        plan = run_story_chain(m, d, dry_run=True)
        assert plan["acts"][1]["would_skip_cached"] is True
        assert json.loads(meta_p.read_text())["fingerprint"] == legacy  # dry-run never writes the migration
        mk = _MockGFlowBackend(["navy"])
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=mk)
        assert len(mk.calls) == 0
        assert json.loads(meta_p.read_text())["fingerprint"] != legacy  # real run migrated it
        # a changed independent input still invalidates (a2 prompt) and its dependent tail (a3)
        m["acts"][1]["prompt"] = "independent v2"
        plan = run_story_chain(m, d, dry_run=True)
        assert [x["would_skip_cached"] for x in plan["acts"]] == [True, False, False]

        # I3: stale legacy cache must NOT migrate when the old tail changed (a1 regenerated)
        d = tmp / "i3"
        m = {"name": "i3", "backend": "gflow", "max_total_credits": 1200, "max_credits_per_act": 100,
             "acts": acts_def()}
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=_MockGFlowBackend(["navy"]))
        legacy = compute_act_fingerprint(m, m["acts"][1], "gflow", "anchor", str(d / "a1_lastframe.png"), _legacy_anchor_tail=True)
        meta = json.loads((d / "a2.meta.json").read_text())
        meta["fingerprint"] = legacy
        (d / "a2.meta.json").write_text(json.dumps(meta))
        m["acts"] = acts_def("v2")
        plan = run_story_chain(m, d, dry_run=True)
        assert [x["would_skip_cached"] for x in plan["acts"]] == [False, False, False]

        # I4: an act whose ref_image is an upstream act's tail frame is dependent; preflight must count it
        d = tmp / "i4"
        d.mkdir()
        extract_last_frame(wb, d / "a1_lastframe.png")
        acts = [
            {"id": "a1", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "v1"},
            {"id": "a2", "type": "anchor", "whitebox_mp4": str(wb), "prompt": "uses a1 tail as ref",
             "ref_images": [str(d / "a1_lastframe.png")]},
        ]
        m = {"name": "i4", "backend": "gflow", "max_total_credits": 300, "max_credits_per_act": 100, "acts": acts}
        run_story_chain(m, d, fail_on_seam_warning=False, backend_override=_MockGFlowBackend(["navy"]))
        acts[0]["prompt"] = "v2"
        # only 100 credits remain: regenerating a1 AND the dependent a2 needs 200 -> preflight rejects BEFORE any call
        mk = _MockGFlowBackend(["red"])
        _raises(ValueError, lambda: run_story_chain(m, d, fail_on_seam_warning=False, backend_override=mk), "exhausted")
        assert len(mk.calls) == 0
        plan_m = {**m, "max_total_credits": 800}
        plan = run_story_chain(plan_m, d, dry_run=True)
        assert [x["would_skip_cached"] for x in plan["acts"]] == [False, False]
        assert plan["acts"][1]["cascaded_invalidation"] is True
        print("✅ Issue #2 independent-anchor cache + legacy migration + dependency-aware preflight PASS")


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
    test_residual_boundary_regressions()
    test_independent_anchor_cache_and_dependency_preflight()
    test_cli_and_live_mcp_stdio()
    print("\n🎉 All MotionLock v0.4 transactional & regression tests PASSED!")
