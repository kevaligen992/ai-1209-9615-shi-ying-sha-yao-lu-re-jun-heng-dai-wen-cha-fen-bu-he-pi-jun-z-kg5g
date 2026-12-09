"""Unit tests for SQLite WAL rule ledger, optimistic lock, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from silica_kiln_pad.kiln_ledger_wal import (
    IdempotencyPayloadConflictError,
    KilnLedgerWalService,
    OptimisticLockConflictError,
    ShardContribution,
    ShardRetractionError,
    StaleRuleEpochError,
)


class TestKilnLedgerWal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "kiln_wal.sqlite3")
        self.ledger = KilnLedgerWalService(self.db_path)
        self.v1 = self.ledger.register_rule_version(
            "v1.0",
            zone_targets={"SOAK_B": 1480.0},
            zone_scales={"SOAK_B": 1.0},
        )

    def tearDown(self) -> None:
        self.ledger.close()
        self._tmp.cleanup()

    def test_wal_journal_mode_enabled_on_disk_db(self) -> None:
        self.assertEqual(self.ledger.wal_mode(), "wal")

    def test_idempotent_replay_returns_same_receipt_without_double_count(self) -> None:
        shards = [
            ShardContribution("sh0", 3, 3.0, 6.0, 1.5, 900.0),
            ShardContribution("sh1", 2, 2.0, 4.0, 0.5, 600.0),
        ]
        first = self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-b1",
            expected_lock_rev=self.v1.lock_rev,
            rule_version=self.v1.version_id,
            epoch_token=self.v1.epoch_token,
            shards=shards,
        )
        replay = self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-b1",
            expected_lock_rev=self.v1.lock_rev,
            rule_version=self.v1.version_id,
            epoch_token=self.v1.epoch_token,
            shards=shards,
        )
        self.assertFalse(first.replayed)
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.active_count, 5)
        self.assertAlmostEqual(replay.net_mean_delta, 2.0, places=12)

    def test_idempotency_key_conflict_on_mutated_payload(self) -> None:
        shards_a = [ShardContribution("sh0", 2, 2.0, 4.0, 0.5, 400.0)]
        shards_b = [ShardContribution("sh0", 2, 2.0, 8.0, 0.5, 400.0)]
        self.ledger.commit_batch(
            batch_id="b-2",
            idempotency_key="idem-b2",
            expected_lock_rev=self.v1.lock_rev,
            rule_version=self.v1.version_id,
            epoch_token=self.v1.epoch_token,
            shards=shards_a,
        )
        with self.assertRaises(IdempotencyPayloadConflictError):
            self.ledger.commit_batch(
                batch_id="b-2",
                idempotency_key="idem-b2",
                expected_lock_rev=self.v1.lock_rev + 1,
                rule_version=self.v1.version_id,
                epoch_token=self.v1.epoch_token,
                shards=shards_b,
            )

    def test_optimistic_lock_conflict_rejects_stale_revision(self) -> None:
        shards = [ShardContribution("sh0", 1, 1.0, 1.0, 0.0, 100.0)]
        with self.assertRaises(OptimisticLockConflictError):
            self.ledger.commit_batch(
                batch_id="b-stale",
                idempotency_key="idem-stale",
                expected_lock_rev=self.v1.lock_rev + 99,
                rule_version=self.v1.version_id,
                epoch_token=self.v1.epoch_token,
                shards=shards,
            )

    def test_late_shard_retraction_recomputes_net_ledger_totals(self) -> None:
        shards = [
            ShardContribution("sh0", 2, 2.0, 4.0, 0.5, 400.0),
            ShardContribution("sh1", 3, 3.0, 15.0, 2.0, 900.0),
        ]
        receipt = self.ledger.commit_batch(
            batch_id="b-retract",
            idempotency_key="idem-retract",
            expected_lock_rev=self.v1.lock_rev,
            rule_version=self.v1.version_id,
            epoch_token=self.v1.epoch_token,
            shards=shards,
        )
        updated = self.ledger.retract_shard(
            batch_id="b-retract",
            shard_id="sh1",
            expected_lock_rev=receipt.lock_rev,
        )
        self.assertEqual(updated.status, "PARTIAL_RETRACTED")
        self.assertEqual(updated.active_count, 2)
        self.assertAlmostEqual(updated.net_mean_delta, 2.0, places=12)
        self.assertAlmostEqual(updated.net_flux_sum, 400.0, places=12)
        with self.assertRaises(ShardRetractionError):
            self.ledger.retract_shard(
                batch_id="b-retract",
                shard_id="sh1",
                expected_lock_rev=updated.lock_rev,
            )

    def test_rule_rollback_rotates_epoch_and_blocks_old_epoch(self) -> None:
        v2 = self.ledger.register_rule_version(
            "v2.0",
            zone_targets={"SOAK_B": 1490.0},
            zone_scales={"SOAK_B": 1.5},
        )
        restored = self.ledger.rollback_rule_version(
            target_version="v1.0",
            expected_lock_rev=v2.lock_rev,
            reason="drift-exceeded",
        )
        self.assertEqual(restored.version_id, "v1.0")
        self.assertNotEqual(restored.epoch_token, self.v1.epoch_token)
        self.assertNotEqual(restored.epoch_token, v2.epoch_token)
        with self.assertRaises(StaleRuleEpochError):
            self.ledger.assert_current_epoch(v2.version_id, v2.epoch_token)
        with self.assertRaises(StaleRuleEpochError):
            self.ledger.assert_current_epoch(self.v1.version_id, self.v1.epoch_token)


if __name__ == "__main__":
    unittest.main()
