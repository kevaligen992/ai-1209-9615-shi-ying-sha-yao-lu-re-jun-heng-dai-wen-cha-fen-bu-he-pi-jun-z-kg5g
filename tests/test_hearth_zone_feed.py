"""Unit tests for pusher-kiln telemetry intake, slicing, and future-cycle fence."""

from __future__ import annotations

import math
import unittest

from silica_kiln_pad.hearth_zone_feed import (
    FutureCycleFenceError,
    HearthZoneFeedService,
    SlotRole,
    ZoneFeedError,
    ZoneTraySample,
)


class TestHearthZoneFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = HearthZoneFeedService(fault_floor_c=-900.0, slots_per_push=6)

    def test_empty_pusher_and_spacer_roles_preserved(self) -> None:
        raw = [
            {
                "sample_id": "s1",
                "zone_id": "SOAK_B",
                "cycle_id": 4,
                "push_ts_sec": 100.0,
                "tray_seq": 0,
                "temp_c": 1481.5,
                "flux_mw": 410.0,
                "role": "ACTIVE_QUARTZ",
            },
            {
                "sample_id": "s2",
                "zone_id": "SOAK_B",
                "cycle_id": 4,
                "push_ts_sec": 100.0,
                "tray_seq": 1,
                "temp_c": 22.0,
                "flux_mw": 999.0,
                "role": "EMPTY_PUSHER",
            },
            {
                "sample_id": "s3",
                "zone_id": "SOAK_B",
                "cycle_id": 4,
                "push_ts_sec": 100.0,
                "tray_seq": 2,
                "temp_c": -9999.0,
                "flux_mw": 500.0,
                "role": "SPACER_CERAMIC",
            },
        ]
        summary = self.feed.slice_kiln_batches(raw, cutoff_cycle=5)
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.padded_count, 2)
        self.assertEqual(summary.fault_count, 0)

    def test_sensor_sentinels_downgraded_to_fault(self) -> None:
        samples = [
            ZoneTraySample("f1", "SOAK_B", "sh0", 2, 50.0, 0, None, 100.0, 1.0, SlotRole.ACTIVE_QUARTZ),
            ZoneTraySample("f2", "SOAK_B", "sh0", 2, 50.0, 1, -999.0, 100.0, 1.0, SlotRole.ACTIVE_QUARTZ),
            ZoneTraySample("f3", "SOAK_B", "sh0", 2, 50.0, 2, math.nan, 100.0, 1.0, SlotRole.ACTIVE_QUARTZ),
            ZoneTraySample("ok", "SOAK_B", "sh0", 2, 50.0, 3, 1480.0, 100.0, 1.0, SlotRole.ACTIVE_QUARTZ),
        ]
        summary = self.feed.slice_kiln_batches(samples, cutoff_cycle=3)
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.fault_count, 3)

    def test_future_cycle_and_timestamp_fence_isolates_ahead_records(self) -> None:
        samples = [
            ZoneTraySample("c1", "EQUIL_C", "sh0", 5, 200.0, 0, 1515.0, 300.0),
            ZoneTraySample("c2", "EQUIL_C", "sh0", 6, 250.0, 0, 1900.0, 9999.0),
            ZoneTraySample("c3", "EQUIL_C", "sh0", 5, 210.0, 1, 1750.0, 8888.0),
        ]
        summary = self.feed.slice_kiln_batches(samples, cutoff_cycle=5, cutoff_ts_sec=205.0)
        self.assertEqual(summary.admitted_count, 1)
        self.assertEqual(summary.fenced_future_count, 2)
        self.assertEqual(summary.slices[0].samples[0].sample_id, "c1")

    def test_strict_future_fence_raises_error(self) -> None:
        samples = [ZoneTraySample("ahead", "COOL_D", "sh0", 10, 500.0, 0, 940.0, 120.0)]
        with self.assertRaises(FutureCycleFenceError):
            self.feed.slice_kiln_batches(samples, cutoff_cycle=9, strict_fence=True)

    def test_custom_uneven_batch_sizes_and_canonical_ordering(self) -> None:
        samples = [
            ZoneTraySample("b", "SOAK_B", "sh0", 2, 100.0, 2, 1482.0, 400.0),
            ZoneTraySample("a", "PREHEAT_A", "sh0", 1, 80.0, 0, 1121.0, 300.0),
            ZoneTraySample("c", "SOAK_B", "sh0", 2, 100.0, 1, 1479.0, 400.0),
            ZoneTraySample("d", "SOAK_B", "sh0", 2, 100.0, 0, 1480.0, 400.0),
        ]
        summary = self.feed.slice_kiln_batches(samples, cutoff_cycle=5, batch_sizes=(1, 2, 1))
        self.assertEqual([len(s.samples) for s in summary.slices], [1, 2, 1])
        flattened_ids = [item.sample_id for sl in summary.slices for item in sl.samples]
        self.assertEqual(flattened_ids, ["a", "d", "c", "b"])

    def test_pad_push_frame_rectangularizes_slots(self) -> None:
        base = [
            ZoneTraySample("p0", "SOAK_B", "sh0", 3, 150.0, 0, 1480.0, 410.0),
            ZoneTraySample("p1", "SOAK_B", "sh0", 3, 150.0, 1, 1481.0, 412.0),
        ]
        padded = self.feed.pad_push_frame(
            base,
            zone_id="SOAK_B",
            cycle_id=3,
            push_ts_sec=150.0,
            role=SlotRole.SPACER_CERAMIC,
        )
        self.assertEqual(len(padded), 6)
        self.assertEqual(sum(1 for item in padded if item.role == SlotRole.SPACER_CERAMIC), 4)

    def test_invalid_feed_inputs_rejected(self) -> None:
        with self.assertRaises(ZoneFeedError):
            self.feed.slice_kiln_batches([], cutoff_cycle=-1)
        with self.assertRaises(ZoneFeedError):
            self.feed.normalize_sample(
                {"sample_id": " ", "zone_id": "SOAK_B", "cycle_id": 1, "push_ts_sec": 1.0}
            )


if __name__ == "__main__":
    unittest.main()
