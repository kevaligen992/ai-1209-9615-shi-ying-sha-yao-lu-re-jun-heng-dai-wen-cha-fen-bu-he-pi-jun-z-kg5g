"""Unit tests for deterministic cross-zone and cross-shard thermal reduction."""

from __future__ import annotations

import random
import unittest

from silica_kiln_pad.hearth_zone_feed import HearthZoneFeedService, SlotRole, ZoneTraySample
from silica_kiln_pad.kiln_ledger_wal import KilnRuleSnapshot
from silica_kiln_pad.quartz_flux_reduce import FluxReduceError, QuartzFluxReduceService
from silica_kiln_pad.spacer_bay_isolator import SpacerBayIsolatorService


class TestQuartzFluxReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = HearthZoneFeedService(slots_per_push=8)
        self.isolator = SpacerBayIsolatorService()
        self.reducer = QuartzFluxReduceService()
        self.rule = KilnRuleSnapshot(
            version_id="v1.0",
            epoch_token="ep-1",
            lock_rev=1,
            zone_targets={"PREHEAT_A": 1120.0, "SOAK_B": 1480.0, "EQUIL_C": 1515.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.25, "EQUIL_C": 1.4},
        )
        self.samples = [
            ZoneTraySample("t1", "PREHEAT_A", "shard-0", 1, 100.0, 0, 1123.2, 310.5, 1.2),
            ZoneTraySample("t2", "SOAK_B", "shard-1", 1, 100.0, 1, 1477.4, 412.8, 0.8),
            ZoneTraySample("t3", "EQUIL_C", "shard-2", 2, 200.0, 0, 1519.1, 520.3, 1.5),
            ZoneTraySample("pad", "SOAK_B", "shard-1", 2, 200.0, 1, -9999.0, 9999.0, 0.0, SlotRole.SPACER_CERAMIC),
            ZoneTraySample("t4", "SOAK_B", "shard-0", 2, 200.0, 2, 1484.7, 430.1, 1.1),
            ZoneTraySample("t5", "PREHEAT_A", "shard-2", 3, 300.0, 0, 1117.6, 298.4, 0.9),
            ZoneTraySample("t6", "EQUIL_C", "shard-0", 3, 300.0, 1, 1512.0, 501.2, 1.3),
        ]

    def _reduce_with(self, samples, *, micro_batch_size=None, batch_sizes=None):
        summary = self.feed.slice_kiln_batches(
            samples, cutoff_cycle=5, micro_batch_size=micro_batch_size, batch_sizes=batch_sizes
        )
        aligned = self.isolator.isolate_many(summary.slices, self.rule)
        return self.reducer.reduce_slices(aligned)

    def test_single_micro_full_batch_numerical_equivalence(self) -> None:
        full_agg = self._reduce_with(self.samples, micro_batch_size=None)
        single_agg = self._reduce_with(self.samples, micro_batch_size=1)
        uneven_agg = self._reduce_with(self.samples, batch_sizes=(1, 3, 2))

        for other in (single_agg, uneven_agg):
            self.assertEqual(other.active_count, full_agg.active_count)
            self.assertAlmostEqual(other.weight_sum, full_agg.weight_sum, places=13)
            self.assertAlmostEqual(other.mean_delta, full_agg.mean_delta, places=13)
            self.assertAlmostEqual(other.variance, full_agg.variance, places=13)
            self.assertAlmostEqual(other.flux_sum, full_agg.flux_sum, places=13)

    def test_arbitrary_shuffle_order_invariance(self) -> None:
        ref = self._reduce_with(self.samples, micro_batch_size=3)
        rng = random.Random(2026)
        for _ in range(5):
            perm = list(self.samples)
            rng.shuffle(perm)
            got = self._reduce_with(perm, micro_batch_size=2)
            self.assertAlmostEqual(got.mean_delta, ref.mean_delta, places=14)
            self.assertAlmostEqual(got.variance, ref.variance, places=14)
            self.assertAlmostEqual(got.flux_sum, ref.flux_sum, places=14)

    def test_multi_shard_partial_merge_order_invariance(self) -> None:
        ref = self._reduce_with(self.samples, micro_batch_size=None)
        reversed_shards = list(reversed(ref.shard_partials))
        merged = self.reducer.merge_partials(reversed_shards)
        self.assertAlmostEqual(merged.mean_delta, ref.mean_delta, places=14)
        self.assertAlmostEqual(merged.variance, ref.variance, places=14)
        self.assertAlmostEqual(merged.flux_sum, ref.flux_sum, places=14)

    def test_empty_shard_combines_as_identity_element(self) -> None:
        ref = self._reduce_with(self.samples, micro_batch_size=None)
        empty = self.reducer.empty_state("empty-shard", self.rule.version_id, self.rule.epoch_token)
        combined = self.reducer.combine_two(empty, ref.shard_partials[0])
        self.assertAlmostEqual(combined.mean_delta, ref.shard_partials[0].mean_delta, places=14)
        self.assertAlmostEqual(combined.m2_sum, ref.shard_partials[0].m2_sum, places=14)

    def test_cross_epoch_partial_merge_raises_error(self) -> None:
        ref = self._reduce_with(self.samples, micro_batch_size=None)
        other = self.reducer.empty_state("s-other", "v2.0", "ep-2")
        with self.assertRaises(FluxReduceError):
            self.reducer.combine_two(ref.shard_partials[0], other)

    def test_ledger_contributions_export_matches_active_shards(self) -> None:
        agg = self._reduce_with(self.samples, micro_batch_size=2)
        contribs = self.reducer.to_ledger_contributions(agg)
        self.assertEqual(len(contribs), 3)
        self.assertEqual(sum(c.active_count for c in contribs), agg.active_count)
        self.assertAlmostEqual(sum(c.flux_sum for c in contribs), agg.flux_sum, places=12)


if __name__ == "__main__":
    unittest.main()
