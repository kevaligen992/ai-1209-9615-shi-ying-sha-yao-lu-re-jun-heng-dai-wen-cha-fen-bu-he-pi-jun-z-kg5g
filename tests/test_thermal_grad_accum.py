"""Unit tests for thermal heat-loss gradient accumulation, clipping, and version binding."""

from __future__ import annotations

import math
import unittest

from silica_kiln_pad.hearth_zone_feed import HearthZoneFeedService, SlotRole, ZoneTraySample
from silica_kiln_pad.kiln_ledger_wal import KilnRuleSnapshot
from silica_kiln_pad.quartz_flux_reduce import QuartzFluxReduceService
from silica_kiln_pad.spacer_bay_isolator import SpacerBayIsolatorService
from silica_kiln_pad.thermal_grad_accum import (
    StaleAccumulatorError,
    ThermalGradAccumService,
    ThermalGradError,
)


class TestThermalGradAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = HearthZoneFeedService(slots_per_push=8)
        self.isolator = SpacerBayIsolatorService()
        self.reducer = QuartzFluxReduceService()
        self.grad_svc = ThermalGradAccumService(base_lr=0.1)
        self.rule_v1 = KilnRuleSnapshot(
            version_id="v1.0",
            epoch_token="ep-1",
            lock_rev=1,
            zone_targets={"PREHEAT_A": 1120.0, "SOAK_B": 1480.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.25},
            grad_clip_norm=5.0,
            schedule_decay=0.5,
        )

    def _build_samples(self) -> list[ZoneTraySample]:
        return [
            ZoneTraySample("g1", "PREHEAT_A", "sh0", 1, 100.0, 0, 1123.0, 300.0, 2.0),
            ZoneTraySample("g2", "PREHEAT_A", "sh0", 1, 100.0, 1, 1121.0, 305.0, 1.0),
            ZoneTraySample("g3", "SOAK_B", "sh1", 1, 100.0, 2, 1482.0, 410.0, 1.5),
            ZoneTraySample("pad", "SOAK_B", "sh1", 1, 100.0, 3, -9999.0, 9999.0, 0.0, SlotRole.EMPTY_PUSHER),
            ZoneTraySample("g4", "SOAK_B", "sh1", 2, 200.0, 0, 1479.0, 398.0, 0.5),
        ]

    def test_micro_batch_accumulation_matches_full_batch_gradient(self) -> None:
        samples = self._build_samples()
        full_slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(samples, cutoff_cycle=5, micro_batch_size=None).slices,
            self.rule_v1,
        )
        st_full = self.grad_svc.create_state(self.rule_v1)
        self.grad_svc.accumulate_aggregate(st_full, self.reducer.reduce_slices(full_slices), self.rule_v1)
        res_full = self.grad_svc.finalize_step(st_full, self.rule_v1)

        micro_slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(samples, cutoff_cycle=5, micro_batch_size=1).slices,
            self.rule_v1,
        )
        st_micro = self.grad_svc.create_state(self.rule_v1)
        for sl in micro_slices:
            self.grad_svc.accumulate_aggregate(st_micro, self.reducer.reduce_slices([sl]), self.rule_v1)
        res_micro = self.grad_svc.finalize_step(st_micro, self.rule_v1)

        self.assertEqual(res_micro.total_active_count, res_full.total_active_count)
        self.assertAlmostEqual(res_micro.mean_loss, res_full.mean_loss, places=12)
        for zid in res_full.zone_gradients:
            self.assertAlmostEqual(res_micro.zone_gradients[zid], res_full.zone_gradients[zid], places=12)

    def test_gradient_norm_clipping_caps_l2_norm(self) -> None:
        hot_samples = [
            ZoneTraySample("h1", "PREHEAT_A", "sh0", 1, 100.0, 0, 1140.0, 500.0, 1.0),
            ZoneTraySample("h2", "SOAK_B", "sh0", 1, 100.0, 1, 1500.0, 600.0, 1.0),
        ]
        slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(hot_samples, cutoff_cycle=2).slices, self.rule_v1
        )
        st = self.grad_svc.create_state(self.rule_v1)
        self.grad_svc.accumulate_aggregate(st, self.reducer.reduce_slices(slices), self.rule_v1)
        res = self.grad_svc.finalize_step(st, self.rule_v1)
        self.assertTrue(res.was_clipped)
        self.assertAlmostEqual(res.clipped_l2_norm, 5.0, places=12)
        self.assertGreater(res.raw_l2_norm, 5.0)

    def test_schedule_decay_halves_effective_lr_each_step(self) -> None:
        st = self.grad_svc.create_state(self.rule_v1)
        samples = self._build_samples()
        slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(samples, cutoff_cycle=5).slices, self.rule_v1
        )
        agg = self.reducer.reduce_slices(slices)
        self.grad_svc.accumulate_aggregate(st, agg, self.rule_v1)
        step0 = self.grad_svc.finalize_step(st, self.rule_v1)
        self.grad_svc.accumulate_aggregate(st, agg, self.rule_v1)
        step1 = self.grad_svc.finalize_step(st, self.rule_v1)

        self.assertAlmostEqual(step0.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(step1.effective_lr, 0.05, places=12)

    def test_all_padded_step_returns_zero_gradients_without_div_zero(self) -> None:
        pads = [ZoneTraySample("p0", "SOAK_B", "sh0", 1, 100.0, 0, 25.0, 0.0, 0.0, SlotRole.SPACER_CERAMIC)]
        slices = self.isolator.isolate_many(self.feed.slice_kiln_batches(pads, cutoff_cycle=2).slices, self.rule_v1)
        st = self.grad_svc.create_state(self.rule_v1)
        self.grad_svc.accumulate_aggregate(st, self.reducer.reduce_slices(slices), self.rule_v1)
        res = self.grad_svc.finalize_step(st, self.rule_v1)
        self.assertEqual(res.total_active_count, 0)
        self.assertEqual(res.mean_loss, 0.0)
        self.assertEqual(res.zone_gradients, {})
        self.assertTrue(math.isfinite(res.clipped_l2_norm))

    def test_stale_epoch_accumulator_rejected_and_quarantined(self) -> None:
        st = self.grad_svc.create_state(self.rule_v1)
        rule_v2 = KilnRuleSnapshot(
            version_id="v2.0",
            epoch_token="ep-2",
            lock_rev=2,
            zone_targets={"SOAK_B": 1485.0},
            zone_scales={"SOAK_B": 1.25},
        )
        samples = self._build_samples()
        slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(samples, cutoff_cycle=5).slices, rule_v2
        )
        agg_v2 = self.reducer.reduce_slices(slices)
        with self.assertRaises(StaleAccumulatorError):
            self.grad_svc.accumulate_aggregate(st, agg_v2, rule_v2)
        self.assertTrue(st.quarantined)

    def test_invalid_learning_rate_raises_error(self) -> None:
        with self.assertRaises(ThermalGradError):
            ThermalGradAccumService(base_lr=0.0)


if __name__ == "__main__":
    unittest.main()
