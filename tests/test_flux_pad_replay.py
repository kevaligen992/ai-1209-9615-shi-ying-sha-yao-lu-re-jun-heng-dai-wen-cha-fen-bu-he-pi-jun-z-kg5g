"""Unit tests for padding-mask parity verifier, fault replay, and bench probe."""

from __future__ import annotations

import unittest

from silica_kiln_pad.flux_pad_replay import FluxPadReplayService
from silica_kiln_pad.hearth_zone_feed import SlotRole


class TestFluxPadReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.replay = FluxPadReplayService()

    def test_fault_replay_suite_passes_all_invariants(self) -> None:
        report = self.replay.run_fault_replay(seed=9615)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.checks), 5)
        for check in report.checks:
            self.assertTrue(check.passed, f"{check.check_name} failed: {check.details}")

    def test_synthetic_tray_builder_deterministic_across_calls(self) -> None:
        a = self.replay.build_synthetic_trays(30, seed=123, include_padding=True)
        b = self.replay.build_synthetic_trays(30, seed=123, include_padding=True)
        self.assertEqual(a, b)
        self.assertTrue(any(item.role != SlotRole.ACTIVE_QUARTZ for item in a))

    def test_bench_probe_tracks_linear_memory_and_zero_pad_leak(self) -> None:
        small = self.replay.run_bench(items=40, micro_batch_size=8)
        medium = self.replay.run_bench(items=80, micro_batch_size=8)
        self.assertLessEqual(small.parity_max_diff, 1e-12)
        self.assertLessEqual(small.padding_leak_delta, 1e-12)
        self.assertLessEqual(medium.parity_max_diff, 1e-12)
        self.assertGreater(medium.items_per_sec, 0.0)
        self.assertGreater(medium.peak_mem_kb, 0.0)

    def test_fault_replay_json_serialization_shape(self) -> None:
        payload = self.replay.run_fault_replay(seed=77).to_dict()
        self.assertIn("all_passed", payload)
        self.assertIn("checks", payload)
        self.assertEqual(payload["seed"], 77)

    def test_bench_probe_json_serialization_shape(self) -> None:
        payload = self.replay.run_bench(items=40, micro_batch_size=10).to_dict()
        self.assertEqual(payload["items"], 40)
        self.assertEqual(payload["micro_batch_size"], 10)
        self.assertIn("peak_mem_kb", payload)
        self.assertIn("bytes_per_item", payload)


if __name__ == "__main__":
    unittest.main()
