#!/usr/bin/env python3
"""Regression tests for budget ledger validation.

Run: python3 -m unittest chain.test_budget_ledger
"""

import json
import tempfile
import unittest
from pathlib import Path

from chain.runner import run_story_chain
from chain.test_chain_v04 import _MockGFlowBackend, _make_synthetic_clip


class BudgetLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        whitebox = self.root / "whitebox.mp4"
        _make_synthetic_clip(whitebox, "navy", with_audio=False)
        self.manifest = {
            "name": "ledger",
            "backend": "gflow",
            "max_total_credits": 100,
            "max_credits_per_act": 100,
            "width": 320,
            "height": 180,
            "acts": [{"id": "a1", "type": "anchor", "whitebox_mp4": str(whitebox), "prompt": "a1"}],
        }

    def assert_rejected_entry(self, name: str, entry: object) -> None:
        out = self.root / name
        out.mkdir()
        ledger = {"schema": "motionlock-budget-ledger-v1", "entries": [entry]}
        ledger_path = out / "budget_ledger.json"
        ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
        backend = _MockGFlowBackend(["navy"], fail_on_call=0)

        with self.assertRaises(RuntimeError):
            run_story_chain(self.manifest, out, backend_override=backend)

        self.assertEqual(backend.calls, [])
        self.assertEqual(json.loads(ledger_path.read_text(encoding="utf-8")), ledger)

    def test_unknown_status_stops_before_dispatch(self) -> None:
        self.assert_rejected_entry("unknown", {"cap": 100, "status": "succeeded_typo"})

    def test_malformed_entries_stop_before_dispatch(self) -> None:
        entries = [
            {"cap": 100},
            {"status": "succeeded"},
            {"cap": -1, "status": "succeeded"},
            {"cap": 0, "status": "reserved"},
            {"cap": "100", "status": "succeeded"},
            {"cap": True, "status": "reserved"},
            {"cap": 1.5, "status": "succeeded"},
            None,
        ]
        for index, entry in enumerate(entries):
            with self.subTest(entry=entry):
                self.assert_rejected_entry(f"invalid-{index}", entry)

    def test_valid_statuses_all_count_against_budget(self) -> None:
        out = self.root / "valid"
        out.mkdir()
        ledger = {
            "schema": "motionlock-budget-ledger-v1",
            "entries": [
                {"cap": 30, "status": "reserved"},
                {"cap": 30, "status": "succeeded"},
                {"cap": 30, "status": "failed_unknown_charge"},
            ],
        }
        (out / "budget_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
        backend = _MockGFlowBackend(["navy"])
        result = run_story_chain(self.manifest, out, backend_override=backend)

        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0]["max_credits"], 10)
        self.assertEqual(result["budget"]["committed_budget_cap"], 100)


if __name__ == "__main__":
    unittest.main()
