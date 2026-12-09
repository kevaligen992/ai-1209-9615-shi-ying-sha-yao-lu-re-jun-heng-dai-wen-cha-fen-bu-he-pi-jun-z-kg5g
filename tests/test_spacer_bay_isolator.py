"""Unit tests for spacer-bay masking, anchor-shifted scaling, and variance guards."""

from __future__ import annotations

import math
import unittest

from silica_kiln_pad.hearth_zone_feed import HearthZoneFeedService, SlotRole, ZoneTraySample
from silica_kiln_pad.kiln_ledger_wal import KilnRuleSnapshot
from silica_kiln_pad.spacer_bay_isolator import BayIsolatorError, SpacerBayIsolatorService


class TestSpacerBayIsolator(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = HearthZoneFeedService(slots_per_push=8)
        self.isolator = SpacerBayIsolatorService(fault_floor_c=-900.0, variance_floor=1e-12)
        self.rule = KilnRuleSnapshot(
            version_id="v1.0",
            epoch_token="ep-1",
            lock_rev=1,
            zone_targets={"SOAK_B": 1480.0, "EQUIL_C": 1515.0},
            zone_scales={"SOAK_B": 1.25, "EQUIL_C": 1.4},
        )

    def test_spacer_and_empty_bays_have_strict_zero_contribution(self) -> None:
        active = [
            ZoneTraySample("a1", "SOAK_B", "sh0", 1, 100.0, 0, 1482.0, 410.0, 1.5),
            ZoneTraySample("a2", "SOAK_B", "sh0", 1, 100.0, 1, 1478.0, 395.0, 0.5),
        ]
        padded = list(active) + [
            ZoneTraySample("pad1", "SOAK_B", "sh0", 1, 100.0, 2, 25.0, 99999.0, 0.0, SlotRole.EMPTY_PUSHER),
            ZoneTraySample("pad2", "SOAK_B", "sh0", 1, 100.0, 3, -9999.0, 88888.0, 0.0, SlotRole.SPACER_CERAMIC),
            ZoneTraySample("flt1", "SOAK_B", "sh0", 1, 100.0, 4, -950.0, 77777.0, 2.0, SlotRole.ACTIVE_QUARTZ),
        ]
        s_act = self.feed.slice_kiln_batches(active, cutoff_cycle=2).slices[0]
        s_pad = self.feed.slice_kiln_batches(padded, cutoff_cycle=2).slices[0]

        res_act = self.isolator.isolate_and_scale(s_act, self.rule)
        res_pad = self.isolator.isolate_and_scale(s_pad, self.rule)

        self.assertEqual(res_pad.active_count, 2)
        self.assertEqual(res_pad.masked_count, 3)
        self.assertAlmostEqual(res_pad.mean_delta, res_act.mean_delta, places=14)
        self.assertAlmostEqual(res_pad.variance, res_act.variance, places=14)
        self.assertEqual(res_pad.zone_stats["SOAK_B"].min_delta, res_act.zone_stats["SOAK_B"].min_delta)
        self.assertEqual(res_pad.zone_stats["SOAK_B"].max_delta, res_act.zone_stats["SOAK_B"].max_delta)
        for pt in res_pad.points:
            if not pt.is_active:
                self.assertEqual(pt.effective_weight, 0.0)
                self.assertEqual(pt.scaled_delta, 0.0)
                self.assertEqual(pt.normalized_z, 0.0)
                self.assertEqual(pt.thermal_attention, 0.0)

    def test_all_padded_slice_returns_neutral_empty_bay_result(self) -> None:
        only_pads = [
            ZoneTraySample("p1", "SOAK_B", "sh0", 1, 100.0, 0, 20.0, 0.0, 0.0, SlotRole.EMPTY_PUSHER),
            ZoneTraySample("p2", "SOAK_B", "sh0", 1, 100.0, 1, None, 0.0, 1.0, SlotRole.ACTIVE_QUARTZ),
        ]
        sl = self.feed.slice_kiln_batches(only_pads, cutoff_cycle=2).slices[0]
        res = self.isolator.isolate_and_scale(sl, self.rule)
        self.assertTrue(res.empty_active_bay)
        self.assertTrue(res.constant_zone)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.mean_delta, 0.0)
        self.assertEqual(res.variance, 0.0)

    def test_zero_variance_constant_zone_avoids_divide_by_zero(self) -> None:
        const_trays = [
            ZoneTraySample(f"c{i}", "SOAK_B", "sh0", 1, 100.0, i, 1483.0, 405.0, 1.0)
            for i in range(5)
        ]
        sl = self.feed.slice_kiln_batches(const_trays, cutoff_cycle=2).slices[0]
        res = self.isolator.isolate_and_scale(sl, self.rule)
        self.assertTrue(res.constant_zone)
        self.assertFalse(res.empty_active_bay)
        self.assertEqual(res.variance, 0.0)
        self.assertAlmostEqual(res.mean_delta, 3.75, places=12)
        for pt in res.points:
            self.assertEqual(pt.normalized_z, 0.0)
            self.assertTrue(math.isfinite(pt.thermal_attention))

    def test_large_offset_cancellation_accuracy(self) -> None:
        big_rule = KilnRuleSnapshot(
            version_id="v-big",
            epoch_token="ep-big",
            lock_rev=1,
            zone_targets={"SOAK_B": 1e9},
            zone_scales={"SOAK_B": 1.0},
        )
        trays = [
            ZoneTraySample("o1", "SOAK_B", "sh0", 1, 100.0, 0, 1e9 + 1.0, 10.0, 1.0),
            ZoneTraySample("o2", "SOAK_B", "sh0", 1, 100.0, 1, 1e9 + 3.0, 10.0, 1.0),
        ]
        sl = self.feed.slice_kiln_batches(trays, cutoff_cycle=2).slices[0]
        res = self.isolator.isolate_and_scale(sl, big_rule)
        self.assertAlmostEqual(res.mean_delta, 2.0, places=9)
        self.assertAlmostEqual(res.variance, 1.0, places=9)

    def test_extreme_scale_attention_prevents_overflow_and_underflow(self) -> None:
        extreme_trays = [
            ZoneTraySample("hi", "SOAK_B", "sh0", 1, 100.0, 0, 6480.0, 10.0, 1.0),
            ZoneTraySample("lo", "SOAK_B", "sh0", 1, 100.0, 1, -200.0, 10.0, 1.0),
        ]
        sl = self.feed.slice_kiln_batches(extreme_trays, cutoff_cycle=2).slices[0]
        res = self.isolator.isolate_and_scale(sl, self.rule)
        attn_sum = sum(pt.thermal_attention for pt in res.points)
        self.assertTrue(all(math.isfinite(pt.thermal_attention) for pt in res.points))
        self.assertAlmostEqual(attn_sum, 1.0, places=12)

    def test_invalid_variance_floor_rejected(self) -> None:
        with self.assertRaises(BayIsolatorError):
            SpacerBayIsolatorService(variance_floor=0.0)


if __name__ == "__main__":
    unittest.main()
