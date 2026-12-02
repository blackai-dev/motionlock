#!/usr/bin/env python3
"""Regression tests for interrupted segment cache updates.

Run: python3 -m unittest chain.test_cache_interruption
"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chain.runner as runner
from chain.test_chain_v04 import _MockGFlowBackend, _make_synthetic_clip


class CacheInterruptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        whitebox = root / "whitebox.mp4"
        _make_synthetic_clip(whitebox, "navy", with_audio=False)
        self.out = root / "out"
        self.act = {"id": "a1", "type": "anchor", "whitebox_mp4": str(whitebox), "prompt": "A"}
        self.manifest = {
            "name": "cache",
            "backend": "gflow",
            "max_total_credits": 1000,
            "max_credits_per_act": 100,
            "width": 320,
            "height": 180,
            "acts": [self.act],
        }
        runner.run_story_chain(self.manifest, self.out, backend_override=_MockGFlowBackend(["navy"]))

    def assert_recovery_required(self) -> None:
        self.act["prompt"] = "A"
        backend = _MockGFlowBackend(["green"])
        try:
            result = runner.run_story_chain(self.manifest, self.out, backend_override=backend)
        except RuntimeError as exc:
            self.assertIn("legacy", str(exc).lower())
        else:
            self.fail(f"unsafe cache reuse: skipped={result['acts'][0]['skipped']}, backend calls={len(backend.calls)}")
        self.assertEqual(backend.calls, [])

        recovered = runner.run_story_chain(self.manifest, self.out, force=True, backend_override=backend)
        self.assertFalse(recovered["acts"][0]["skipped"])
        self.assertEqual(len(backend.calls), 1)
        retry = _MockGFlowBackend(["red"])
        cached = runner.run_story_chain(self.manifest, self.out, backend_override=retry)
        self.assertTrue(cached["acts"][0]["skipped"])
        self.assertEqual(retry.calls, [])

    def test_metadata_write_failure_does_not_reuse_new_video_with_old_fingerprint(self) -> None:
        video = self.out / "a1.mp4"
        old_digest = hashlib.sha256(video.read_bytes()).digest()
        self.act["prompt"] = "B"
        original_write = runner._atomic_write_json

        def fail_metadata(path, data):
            if path.name == "a1.meta.json":
                raise OSError("simulated metadata write failure")
            return original_write(path, data)

        with patch.object(runner, "_atomic_write_json", side_effect=fail_metadata):
            with self.assertRaises(OSError):
                runner.run_story_chain(self.manifest, self.out, backend_override=_MockGFlowBackend(["red"]))

        self.assertNotEqual(hashlib.sha256(video.read_bytes()).digest(), old_digest)
        self.assert_recovery_required()

    def test_video_replacement_failure_can_be_recovered(self) -> None:
        video = self.out / "a1.mp4"
        old_digest = hashlib.sha256(video.read_bytes()).digest()
        self.act["prompt"] = "B"
        original_replace = runner.os.replace

        def fail_video_replace(src, dst):
            if Path(src).name == "a1.tmp.mp4":
                raise OSError("simulated video replacement failure")
            return original_replace(src, dst)

        with patch.object(runner.os, "replace", side_effect=fail_video_replace):
            with self.assertRaises(OSError):
                runner.run_story_chain(self.manifest, self.out, backend_override=_MockGFlowBackend(["red"]))

        self.assertEqual(hashlib.sha256(video.read_bytes()).digest(), old_digest)
        self.act["prompt"] = "A"
        backend = _MockGFlowBackend(["green"])
        try:
            result = runner.run_story_chain(self.manifest, self.out, backend_override=backend)
        except RuntimeError as exc:
            self.assertIn("legacy", str(exc).lower())
            self.assertEqual(backend.calls, [])
            result = runner.run_story_chain(self.manifest, self.out, force=True, backend_override=backend)
            self.assertFalse(result["acts"][0]["skipped"])
            self.assertEqual(len(backend.calls), 1)
        else:
            self.assertTrue(result["acts"][0]["skipped"])
            self.assertEqual(hashlib.sha256(video.read_bytes()).digest(), old_digest)
            self.assertEqual(backend.calls, [])


if __name__ == "__main__":
    unittest.main()
