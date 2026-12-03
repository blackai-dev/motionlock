#!/usr/bin/env python3
"""Regression tests for timeout & partial/corrupt temp-file failure paths.

Ensures failure paths (timeout with partial temp output, silent corrupt output from
a backend, crash-leftover `.tmp.mp4` + `reserved` ledger entry, and cascade-triggered
regen failure) are ALWAYS exercised — never bypassed by cached happy-path reruns.

Run:
  python3 -m unittest chain.test_timeout_partial_files
  python3 -m pytest chain/test_timeout_partial_files.py
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from chain.runner import run_story_chain
from chain.test_chain_v04 import _MockGFlowBackend, _make_synthetic_clip


class _CorruptSuccessBackend(_MockGFlowBackend):
    """Backend that returns normally (no exception) but writes a truncated/corrupt MP4."""

    def __init__(self, colors: list[str], corrupt_on_call: int):
        super().__init__(colors)
        self.corrupt_on_call = corrupt_on_call

    def _emit(self, out_mp4: str, idx: int) -> str:
        if idx == self.corrupt_on_call:
            Path(out_mp4).write_bytes(b"\x00\x00\x00\x18ftypmp42TRUNCATED_PARTIAL_STREAM" * 100)
            return str(Path(out_mp4).resolve())
        return super()._emit(out_mp4, idx)


class TimeoutAndPartialFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wb = self.root / "wb.mp4"
        _make_synthetic_clip(self.wb, "navy", duration=1.0, with_audio=False)

    def _two_act_manifest(
        self,
        name: str = "tp",
        max_total_credits: int = 120,
        max_credits_per_act: int = 60,
        a1_prompt: str = "A1",
        a2_prompt: str = "A2",
    ) -> dict:
        return {
            "name": name,
            "backend": "gflow",
            "max_total_credits": max_total_credits,
            "max_credits_per_act": max_credits_per_act,
            "width": 320,
            "height": 180,
            "acts": [
                {"id": "act1", "type": "anchor", "whitebox_mp4": str(self.wb), "prompt": a1_prompt},
                {"id": "act2", "type": "extend", "prompt": a2_prompt},
            ],
        }

    def test_fresh_act2_timeout_with_partial_temp_cleans_up_and_preserves_ledger_reservation(self) -> None:
        """Act 1 succeeds; Act 2 writes partial bytes then times out.

        Verifies:
        - `act2.tmp.mp4` is removed and no half-written `act2.mp4` or `act2.meta.json` exists.
        - `budget_ledger.json` records `succeeded` for act1 and `failed_unknown_charge` for act2.
        - Retrying under the same 120-credit cap halts in preflight (0 backend calls).
        - Retrying after raising budget reuses act1 (skipped=True) and only dispatches act2.
        """
        out = self.root / "fresh_act2_timeout"
        manifest = self._two_act_manifest(name="t1", max_total_credits=120, max_credits_per_act=60)
        backend = _MockGFlowBackend(["navy", "navy"], fail_on_call=1, write_corrupt_before_fail=True)

        with self.assertRaises(RuntimeError):
            run_story_chain(manifest, out, backend_override=backend)

        self.assertEqual(len(backend.calls), 2)
        self.assertTrue((out / "act1.mp4").exists())
        self.assertTrue((out / "act1.meta.json").exists())
        self.assertFalse((out / "act2.tmp.mp4").exists())
        self.assertFalse((out / "act2.mp4").exists())
        self.assertFalse((out / "act2.meta.json").exists())

        ledger = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual([e["id"] for e in ledger["entries"]], ["act1", "act2"])
        self.assertEqual([e["status"] for e in ledger["entries"]], ["succeeded", "failed_unknown_charge"])
        self.assertEqual([e["cap"] for e in ledger["entries"]], [60, 60])

        # Tight budget retry must fail closed in preflight without touching the backend.
        blocked_backend = _MockGFlowBackend(["navy"])
        with self.assertRaises(ValueError) as ctx:
            run_story_chain(manifest, out, backend_override=blocked_backend)
        self.assertIn("exhausted", str(ctx.exception).lower())
        self.assertEqual(blocked_backend.calls, [])

        # Raising max_total_credits allows clean resume: act1 cached, only act2 runs.
        resumed_manifest = {**manifest, "max_total_credits": 180}
        resume_backend = _MockGFlowBackend(["navy"])
        res = run_story_chain(resumed_manifest, out, backend_override=resume_backend)
        self.assertEqual(len(resume_backend.calls), 1)
        self.assertEqual([a["skipped"] for a in res["acts"]], [True, False])
        self.assertEqual(res["budget"]["committed_budget_cap"], 180)
        self.assertTrue((out / "act2.mp4").exists())
        self.assertTrue((out / "act2.meta.json").exists())

    def test_silent_corrupt_temp_output_rejected_by_probe_preserves_prior_clip_and_meta(self) -> None:
        """Backend returns without raising, but writes a truncated/corrupt `.tmp.mp4`.

        `probe_video(seg_tmp_mp4)` must reject it BEFORE `seg_meta_json` is removed or
        `seg_mp4` is replaced, remove `seg_tmp_mp4`, and keep `failed_unknown_charge`.
        """
        out = self.root / "corrupt_return"
        manifest = self._two_act_manifest(name="t2", max_total_credits=300, max_credits_per_act=60)
        run_story_chain(manifest, out, backend_override=_MockGFlowBackend(["navy", "navy"]))

        orig_mp4_sha = hashlib.sha256((out / "act2.mp4").read_bytes()).digest()
        orig_meta = (out / "act2.meta.json").read_text(encoding="utf-8")

        # Change act2 prompt so cache is invalidated and act2 regenerates with a corrupt return.
        updated = self._two_act_manifest(name="t2", max_total_credits=300, max_credits_per_act=60, a2_prompt="A2 v2")
        bad_backend = _CorruptSuccessBackend(["navy"], corrupt_on_call=0)
        with self.assertRaises(RuntimeError):
            run_story_chain(updated, out, backend_override=bad_backend)

        self.assertEqual(len(bad_backend.calls), 1)
        self.assertFalse((out / "act2.tmp.mp4").exists())
        self.assertEqual(hashlib.sha256((out / "act2.mp4").read_bytes()).digest(), orig_mp4_sha)
        self.assertEqual((out / "act2.meta.json").read_text(encoding="utf-8"), orig_meta)

        ledger = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["entries"][-1]["id"], "act2")
        self.assertEqual(ledger["entries"][-1]["status"], "failed_unknown_charge")

        # Reverting to original prompt still cleanly reuses the preserved act2 clip (0 calls).
        reuse_backend = _MockGFlowBackend(["red"])
        reused = run_story_chain(manifest, out, backend_override=reuse_backend)
        self.assertEqual(reuse_backend.calls, [])
        self.assertEqual([a["skipped"] for a in reused["acts"]], [True, True])

    def test_crash_leftover_tmp_and_reserved_ledger_recovered_cleanly(self) -> None:
        """Simulate hard crash (SIGKILL / power loss) mid-generation:

        An uncleaned `act2.tmp.mp4` and a `reserved` ledger entry remain on disk.
        Preflight must count the `reserved` cap; once budget allows, the next run must
        remove the stale `.tmp.mp4`, generate cleanly, and never overshoot `max_total_credits`.
        """
        out = self.root / "hard_crash"
        manifest = self._two_act_manifest(name="t3", max_total_credits=120, max_credits_per_act=60)
        # Complete act1 only by stopping at act2 first, then simulate a SIGKILL-style reserved state.
        run_story_chain(
            {**manifest, "acts": [manifest["acts"][0]]},
            out,
            backend_override=_MockGFlowBackend(["navy"]),
        )
        (out / "act2.tmp.mp4").write_bytes(b"half-downloaded-mp4-from-killed-process" * 50)
        ledger_path = out / "budget_ledger.json"
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        ledger["entries"].append({"id": "act2", "cap": 60, "status": "reserved", "timestamp": 1.0})
        ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

        # With 60 succeeded + 60 reserved == 120, a 120-credit run must refuse before dispatch.
        blocked = _MockGFlowBackend(["navy"])
        with self.assertRaises(ValueError) as ctx:
            run_story_chain(manifest, out, backend_override=blocked)
        self.assertIn("exhausted", str(ctx.exception).lower())
        self.assertEqual(blocked.calls, [])

        # With budget raised to 180, runner cleans up leftover act2.tmp.mp4 and succeeds cleanly.
        recovered_backend = _MockGFlowBackend(["navy"])
        res = run_story_chain({**manifest, "max_total_credits": 180}, out, backend_override=recovered_backend)
        self.assertEqual(len(recovered_backend.calls), 1)
        self.assertEqual([a["skipped"] for a in res["acts"]], [True, False])
        self.assertFalse((out / "act2.tmp.mp4").exists())
        self.assertTrue((out / "act2.mp4").exists())
        self.assertEqual(res["budget"]["committed_budget_cap"], 180)

    def test_cascaded_act2_timeout_with_partial_temp_preserves_prior_act2_and_blocks_under_budget(self) -> None:
        """Completed chain -> act1 prompt edited -> act1 succeeds, cascaded act2 times out with corrupt tmp.

        Verifies:
        - `act2.tmp.mp4` is cleaned up and `act2.mp4` retains its old valid bytes (never corrupted).
        - `budget_ledger.json` records the new act1 `succeeded` and act2 `failed_unknown_charge`.
        - Re-running does NOT falsely treat stale `act2.mp4` as cached (its fingerprint no longer
          matches the new `act1_lastframe.png`), and honors the remaining budget ledger.
        """
        out = self.root / "cascade_timeout"
        m_v1 = self._two_act_manifest(name="t4", max_total_credits=240, max_credits_per_act=60, a1_prompt="A1 v1")
        run_story_chain(m_v1, out, backend_override=_MockGFlowBackend(["navy", "navy"]))
        old_act2_sha = hashlib.sha256((out / "act2.mp4").read_bytes()).digest()

        # Edit act1 prompt: act1 regenerates (red), cascaded act2 fails with partial temp bytes.
        m_v2 = self._two_act_manifest(name="t4", max_total_credits=240, max_credits_per_act=60, a1_prompt="A1 v2")
        fail_backend = _MockGFlowBackend(["red", "red"], fail_on_call=1, write_corrupt_before_fail=True)
        with self.assertRaises(RuntimeError):
            run_story_chain(m_v2, out, fail_on_seam_warning=False, backend_override=fail_backend)

        self.assertEqual(len(fail_backend.calls), 2)
        self.assertFalse((out / "act2.tmp.mp4").exists())
        self.assertEqual(hashlib.sha256((out / "act2.mp4").read_bytes()).digest(), old_act2_sha)

        # Ledger now has 4 x 60 = 240 committed (exhausted). Dry-run must recognize act1 is cached
        # and act2 still needs regeneration, so retrying at 240 credits fails in preflight (0 calls).
        retry_blocked = _MockGFlowBackend(["red"])
        with self.assertRaises(ValueError) as ctx:
            run_story_chain(m_v2, out, fail_on_seam_warning=False, backend_override=retry_blocked)
        self.assertIn("exhausted", str(ctx.exception).lower())
        self.assertEqual(retry_blocked.calls, [])

        # Raising budget to 300: dry-run predicts [skip act1, regen act2]; real run only dispatches act2.
        m_v2_more = {**m_v2, "max_total_credits": 300}
        plan = run_story_chain(m_v2_more, out, dry_run=True)
        self.assertEqual([a["would_skip_cached"] for a in plan["acts"]], [True, False])

        finish_backend = _MockGFlowBackend(["red"])
        res = run_story_chain(m_v2_more, out, backend_override=finish_backend)
        self.assertEqual(len(finish_backend.calls), 1)
        self.assertEqual([a["skipped"] for a in res["acts"]], [True, False])
        self.assertNotEqual(hashlib.sha256((out / "act2.mp4").read_bytes()).digest(), old_act2_sha)


if __name__ == "__main__":
    unittest.main()
