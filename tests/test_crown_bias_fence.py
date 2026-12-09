"""Unit tests for crown-thermocouple drift gating, outlier damping, and epoch fence."""

from __future__ import annotations

import unittest

from silica_kiln_pad.crown_bias_fence import (
    CrownBiasFenceService,
    FutureWindowBaselineError,
    StaleCrownBaselineError,
)
from silica_kiln_pad.hearth_zone_feed import HearthZoneFeedService, ZoneTraySample
from silica_kiln_pad.kiln_ledger_wal import KilnLedgerWalService, StaleRuleEpochError
from silica_kiln_pad.quartz_flux_reduce import QuartzFluxReduceService
from silica_kiln_pad.spacer_bay_isolator import SpacerBayIsolatorService
from silica_kiln_pad.thermal_grad_accum import ThermalGradAccumService


class TestCrownBiasFence(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = KilnLedgerWalService(":memory:")
        self.rule_v1 = self.ledger.register_rule_version(
            "v1.0",
            zone_targets={"PREHEAT_A": 1120.0, "SOAK_B": 1480.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.0},
            crown_drift_threshold_c=15.0,
            outlier_damping_gamma=0.25,
        )
        self.feed = HearthZoneFeedService()
        self.isolator = SpacerBayIsolatorService()
        self.reducer = QuartzFluxReduceService()
        self.grad_svc = ThermalGradAccumService()
        self.crown = CrownBiasFenceService(ema_alpha=0.5)

    def tearDown(self) -> None:
        self.ledger.close()

    def _eval_samples(self, samples, rule, cutoff_cycle=5):
        slices = self.isolator.isolate_many(
            self.feed.slice_kiln_batches(samples, cutoff_cycle=cutoff_cycle).slices, rule
        )
        agg = self.reducer.reduce_slices(slices)
        st = self.grad_svc.create_state(rule)
        self.grad_svc.accumulate_aggregate(st, agg, rule)
        grad = self.grad_svc.finalize_step(st, rule)
        return agg, grad

    def test_in_band_drift_approved_without_damping(self) -> None:
        samples = [
            ZoneTraySample("c1", "SOAK_B", "sh0", 2, 100.0, 0, 1485.0, 400.0, 1.0),
            ZoneTraySample("c2", "PREHEAT_A", "sh0", 2, 100.0, 1, 1124.0, 300.0, 1.0),
        ]
        agg, grad = self._eval_samples(samples, self.rule_v1)
        baseline = self.crown.create_baseline(self.rule_v1, cutoff_cycle=2)
        decision = self.crown.evaluate_and_gate(
            aggregate=agg,
            grad_step=grad,
            baseline=baseline,
            ledger=self.ledger,
            window_cutoff_cycle=5,
            batch_max_cycle=2,
        )
        self.assertTrue(decision.approved)
        self.assertFalse(decision.drift_alert)
        self.assertEqual(decision.damped_zones, ())
        self.assertEqual(baseline.observation_count, 1)

    def test_moderate_outlier_damped_and_approved_with_alert(self) -> None:
        samples = [ZoneTraySample("d1", "SOAK_B", "sh0", 3, 150.0, 0, 1503.0, 450.0, 1.0)]
        agg, grad = self._eval_samples(samples, self.rule_v1)
        baseline = self.crown.create_baseline(self.rule_v1, cutoff_cycle=3)
        decision = self.crown.evaluate_and_gate(
            aggregate=agg,
            grad_step=grad,
            baseline=baseline,
            ledger=self.ledger,
            window_cutoff_cycle=5,
            batch_max_cycle=3,
        )
        self.assertTrue(decision.approved)
        self.assertTrue(decision.drift_alert)
        self.assertEqual(decision.damped_zones, ("SOAK_B",))
        self.assertAlmostEqual(decision.zone_damped_deltas["SOAK_B"], 15.0 + (23.0 - 15.0) * 0.25, places=10)

    def test_extreme_thermocouple_excursion_rejected(self) -> None:
        samples = [ZoneTraySample("x1", "SOAK_B", "sh0", 3, 150.0, 0, 1590.0, 800.0, 1.0)]
        agg, grad = self._eval_samples(samples, self.rule_v1)
        baseline = self.crown.create_baseline(self.rule_v1, cutoff_cycle=3)
        decision = self.crown.evaluate_and_gate(
            aggregate=agg,
            grad_step=grad,
            baseline=baseline,
            ledger=self.ledger,
            window_cutoff_cycle=5,
            batch_max_cycle=3,
        )
        self.assertFalse(decision.approved)
        self.assertTrue(decision.drift_alert)
        self.assertEqual(decision.rationale, "rejected-excessive-crown-drift")

    def test_future_cycle_baseline_update_rejected(self) -> None:
        samples = [ZoneTraySample("f1", "SOAK_B", "sh0", 4, 200.0, 0, 1482.0, 400.0, 1.0)]
        agg, grad = self._eval_samples(samples, self.rule_v1, cutoff_cycle=10)
        baseline = self.crown.create_baseline(self.rule_v1, cutoff_cycle=3)
        with self.assertRaises(FutureWindowBaselineError):
            self.crown.evaluate_and_gate(
                aggregate=agg,
                grad_step=grad,
                baseline=baseline,
                ledger=self.ledger,
                window_cutoff_cycle=3,
                batch_max_cycle=4,
            )

    def test_stale_baseline_blocked_after_rule_rollback(self) -> None:
        baseline_v1 = self.crown.create_baseline(self.rule_v1, cutoff_cycle=5)
        rule_v2 = self.ledger.register_rule_version(
            "v2.0",
            zone_targets={"PREHEAT_A": 1125.0, "SOAK_B": 1485.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.0},
        )
        samples = [ZoneTraySample("r1", "SOAK_B", "sh0", 4, 200.0, 0, 1486.0, 400.0, 1.0)]
        agg_v2, grad_v2 = self._eval_samples(samples, rule_v2)
        with self.assertRaises(StaleCrownBaselineError):
            self.crown.evaluate_and_gate(
                aggregate=agg_v2,
                grad_step=grad_v2,
                baseline=baseline_v1,
                ledger=self.ledger,
                window_cutoff_cycle=5,
                batch_max_cycle=4,
            )
        self.assertTrue(baseline_v1.quarantined)

    def test_quarantined_aggregate_epoch_rejected_by_ledger_check(self) -> None:
        samples = [ZoneTraySample("q1", "SOAK_B", "sh0", 2, 100.0, 0, 1481.0, 400.0, 1.0)]
        agg_v1, grad_v1 = self._eval_samples(samples, self.rule_v1)
        baseline_v1 = self.crown.create_baseline(self.rule_v1, cutoff_cycle=5)
        self.ledger.register_rule_version(
            "v2.0",
            zone_targets={"PREHEAT_A": 1125.0, "SOAK_B": 1485.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.0},
        )
        with self.assertRaises(StaleRuleEpochError):
            self.crown.evaluate_and_gate(
                aggregate=agg_v1,
                grad_step=grad_v1,
                baseline=baseline_v1,
                ledger=self.ledger,
                window_cutoff_cycle=5,
                batch_max_cycle=2,
            )


if __name__ == "__main__":
    unittest.main()
