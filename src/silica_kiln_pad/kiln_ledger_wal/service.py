"""SQLite WAL persistence for kiln calibration rules, commits, and rollbacks."""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import sqlite3
import time
from typing import Sequence
import uuid

from .contracts import (
    BatchCommitReceipt,
    BatchLedgerView,
    IdempotencyPayloadConflictError,
    KilnRuleSnapshot,
    LedgerError,
    OptimisticLockConflictError,
    RuleVersionNotFoundError,
    ShardContribution,
    ShardRetractionError,
    StaleRuleEpochError,
)


class KilnLedgerWalService:
    """Manages rule versions, optimistic-locked commits, and shard retractions."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=3000")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rule_versions (
                version_id TEXT PRIMARY KEY,
                zone_targets_json TEXT NOT NULL,
                zone_scales_json TEXT NOT NULL,
                grad_clip_norm REAL NOT NULL,
                schedule_decay REAL NOT NULL,
                crown_drift_threshold_c REAL NOT NULL,
                outlier_damping_gamma REAL NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ledger_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                lock_rev INTEGER NOT NULL,
                active_version TEXT,
                epoch_token TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_commits (
                batch_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_digest TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                epoch_token TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                active_count INTEGER NOT NULL,
                net_weight_sum REAL NOT NULL,
                net_weighted_delta REAL NOT NULL,
                net_m2 REAL NOT NULL,
                net_flux_sum REAL NOT NULL,
                status TEXT NOT NULL,
                committed_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shard_ledger (
                batch_id TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                active_count INTEGER NOT NULL,
                weight_sum REAL NOT NULL,
                weighted_delta_sum REAL NOT NULL,
                m2_sum REAL NOT NULL,
                flux_sum REAL NOT NULL,
                retracted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (batch_id, shard_id),
                FOREIGN KEY (batch_id) REFERENCES batch_commits(batch_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS quarantined_epochs (
                epoch_token TEXT PRIMARY KEY,
                rule_version TEXT NOT NULL,
                reason TEXT NOT NULL,
                quarantined_at REAL NOT NULL
            );
            """
        )
        row = self._conn.execute("SELECT id FROM ledger_meta WHERE id = 1").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO ledger_meta (id, lock_rev, active_version, epoch_token, updated_at) VALUES (1, 0, NULL, ?, ?)",
                (f"epoch-0-{uuid.uuid4().hex[:8]}", time.time()),
            )

    def wal_mode(self) -> str:
        """Return active SQLite journal_mode string."""
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    def register_rule_version(
        self,
        version_id: str,
        *,
        zone_targets: dict[str, float],
        zone_scales: dict[str, float],
        grad_clip_norm: float = 8.0,
        schedule_decay: float = 0.92,
        crown_drift_threshold_c: float = 18.5,
        outlier_damping_gamma: float = 0.35,
        activate: bool = True,
        expected_lock_rev: int | None = None,
    ) -> KilnRuleSnapshot:
        """Persist a kiln calibration rule version and optionally activate it."""
        if not version_id.strip():
            raise LedgerError("version_id must be non-empty")
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute(
                "SELECT lock_rev, active_version, epoch_token FROM ledger_meta WHERE id = 1"
            ).fetchone()
            cur_rev = int(meta["lock_rev"])
            if expected_lock_rev is not None and cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"Expected lock_rev={expected_lock_rev}, actual={cur_rev}"
                )
            self._conn.execute(
                """INSERT OR REPLACE INTO rule_versions (
                    version_id, zone_targets_json, zone_scales_json, grad_clip_norm,
                    schedule_decay, crown_drift_threshold_c, outlier_damping_gamma, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    version_id, json.dumps(zone_targets, sort_keys=True), json.dumps(zone_scales, sort_keys=True),
                    float(grad_clip_norm), float(schedule_decay), float(crown_drift_threshold_c), float(outlier_damping_gamma), now,
                ),
            )
            new_rev = cur_rev
            if activate:
                old_ver = meta["active_version"]
                old_epoch = str(meta["epoch_token"])
                if old_ver is not None and old_ver != version_id:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO quarantined_epochs (epoch_token, rule_version, reason, quarantined_at) VALUES (?, ?, ?, ?)",
                        (old_epoch, str(old_ver), f"superseded-by-{version_id}", now),
                    )
                new_rev = cur_rev + 1
                new_epoch = f"epoch-{new_rev}-{uuid.uuid4().hex[:8]}"
                self._conn.execute(
                    "UPDATE ledger_meta SET lock_rev = ?, active_version = ?, epoch_token = ?, updated_at = ? WHERE id = 1",
                    (new_rev, version_id, new_epoch, now),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_rule_version(version_id)

    def get_active_rule(self) -> KilnRuleSnapshot:
        """Load currently active kiln calibration rule snapshot."""
        meta = self._conn.execute(
            "SELECT lock_rev, active_version, epoch_token FROM ledger_meta WHERE id = 1"
        ).fetchone()
        active_ver = meta["active_version"]
        if not active_ver:
            raise RuleVersionNotFoundError("No active rule version registered in ledger")
        return self._build_snapshot(str(active_ver), meta)

    def get_rule_version(self, version_id: str) -> KilnRuleSnapshot:
        """Fetch a specific rule version snapshot by version_id."""
        meta = self._conn.execute(
            "SELECT lock_rev, active_version, epoch_token FROM ledger_meta WHERE id = 1"
        ).fetchone()
        return self._build_snapshot(version_id, meta)

    def _build_snapshot(self, version_id: str, meta: sqlite3.Row) -> KilnRuleSnapshot:
        row = self._conn.execute(
            "SELECT * FROM rule_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if row is None:
            raise RuleVersionNotFoundError(f"Rule version '{version_id}' not found")
        is_active = str(meta["active_version"] or "") == version_id
        return KilnRuleSnapshot(
            version_id=str(row["version_id"]),
            epoch_token=str(meta["epoch_token"]) if is_active else f"inactive-{version_id}",
            lock_rev=int(meta["lock_rev"]),
            zone_targets={k: float(v) for k, v in json.loads(row["zone_targets_json"]).items()},
            zone_scales={k: float(v) for k, v in json.loads(row["zone_scales_json"]).items()},
            grad_clip_norm=float(row["grad_clip_norm"]),
            schedule_decay=float(row["schedule_decay"]),
            crown_drift_threshold_c=float(row["crown_drift_threshold_c"]),
            outlier_damping_gamma=float(row["outlier_damping_gamma"]),
            is_active=is_active,
        )

    def assert_current_epoch(self, rule_version: str, epoch_token: str) -> KilnRuleSnapshot:
        """Verify that rule_version and epoch_token match active non-quarantined state."""
        quarantined = self._conn.execute(
            "SELECT reason FROM quarantined_epochs WHERE epoch_token = ?", (epoch_token,)
        ).fetchone()
        if quarantined is not None:
            raise StaleRuleEpochError(
                f"Epoch {epoch_token} was quarantined ({quarantined['reason']})"
            )
        active = self.get_active_rule()
        if active.version_id != rule_version or active.epoch_token != epoch_token:
            raise StaleRuleEpochError(
                f"Stale rule/epoch ({rule_version}, {epoch_token}); active is ({active.version_id}, {active.epoch_token})"
            )
        return active

    @staticmethod
    def _digest_commit_payload(
        batch_id: str, rule_version: str, shards: Sequence[ShardContribution]
    ) -> str:
        ordered = [
            {
                "shard_id": s.shard_id,
                "active_count": s.active_count,
                "weight_sum": round(s.weight_sum, 12),
                "weighted_delta_sum": round(s.weighted_delta_sum, 12),
                "m2_sum": round(s.m2_sum, 12),
                "flux_sum": round(s.flux_sum, 12),
            }
            for s in sorted(shards, key=lambda item: item.shard_id)
        ]
        encoded = json.dumps(
            {"batch_id": batch_id, "rule_version": rule_version, "shards": ordered},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def commit_batch(
        self,
        *,
        batch_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        rule_version: str,
        epoch_token: str,
        shards: Sequence[ShardContribution],
    ) -> BatchCommitReceipt:
        """Atomically commit shard contributions under optimistic lock and idempotency."""
        if not batch_id.strip() or not idempotency_key.strip():
            raise LedgerError("batch_id and idempotency_key must be non-empty")
        digest = self._digest_commit_payload(batch_id, rule_version, shards)
        now = time.time()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT * FROM batch_commits WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != digest:
                    raise IdempotencyPayloadConflictError(
                        f"Idempotency key '{idempotency_key}' reused with conflicting payload"
                    )
                meta = self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()
                mean_delta = (
                    float(existing["net_weighted_delta"]) / float(existing["net_weight_sum"])
                    if float(existing["net_weight_sum"]) > 0.0
                    else 0.0
                )
                self._conn.execute("COMMIT")
                return BatchCommitReceipt(
                    batch_id=str(existing["batch_id"]),
                    idempotency_key=idempotency_key,
                    rule_version=str(existing["rule_version"]),
                    epoch_token=str(existing["epoch_token"]),
                    lock_rev=int(meta["lock_rev"]),
                    active_count=int(existing["active_count"]),
                    net_weight_sum=float(existing["net_weight_sum"]),
                    net_mean_delta=mean_delta,
                    net_flux_sum=float(existing["net_flux_sum"]),
                    replayed=True,
                )

            meta = self._conn.execute(
                "SELECT lock_rev, active_version, epoch_token FROM ledger_meta WHERE id = 1"
            ).fetchone()
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"Optimistic lock mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            if str(meta["active_version"] or "") != rule_version or str(meta["epoch_token"]) != epoch_token:
                raise StaleRuleEpochError(
                    f"Commit epoch ({rule_version}, {epoch_token}) does not match active ({meta['active_version']}, {meta['epoch_token']})"
                )

            net_active = sum(s.active_count for s in shards if not s.retracted)
            net_w = float(sum(Decimal(str(s.weight_sum)) for s in shards if not s.retracted))
            net_wd = float(sum(Decimal(str(s.weighted_delta_sum)) for s in shards if not s.retracted))
            net_m2 = float(sum(Decimal(str(s.m2_sum)) for s in shards if not s.retracted))
            net_flux = float(sum(Decimal(str(s.flux_sum)) for s in shards if not s.retracted))

            new_rev = cur_rev + 1
            self._conn.execute(
                """INSERT INTO batch_commits (
                    batch_id, idempotency_key, payload_digest, rule_version, epoch_token, lock_rev,
                    active_count, net_weight_sum, net_weighted_delta, net_m2, net_flux_sum, status, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)""",
                (
                    batch_id, idempotency_key, digest, rule_version, epoch_token, new_rev,
                    net_active, net_w, net_wd, net_m2, net_flux, now,
                ),
            )
            for shard in sorted(shards, key=lambda item: item.shard_id):
                self._conn.execute(
                    """INSERT INTO shard_ledger (
                        batch_id, shard_id, active_count, weight_sum,
                        weighted_delta_sum, m2_sum, flux_sum, retracted
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        batch_id, shard.shard_id, shard.active_count, shard.weight_sum,
                        shard.weighted_delta_sum, shard.m2_sum, shard.flux_sum, 1 if shard.retracted else 0,
                    ),
                )
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, updated_at = ? WHERE id = 1",
                (new_rev, now),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        mean_delta = net_wd / net_w if net_w > 0.0 else 0.0
        return BatchCommitReceipt(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            rule_version=rule_version,
            epoch_token=epoch_token,
            lock_rev=new_rev,
            active_count=net_active,
            net_weight_sum=net_w,
            net_mean_delta=mean_delta,
            net_flux_sum=net_flux,
            replayed=False,
        )

    def retract_shard(
        self,
        *,
        batch_id: str,
        shard_id: str,
        expected_lock_rev: int,
    ) -> BatchLedgerView:
        """Retract a late or corrupted shard and recompute net active batch totals."""
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"Retract lock mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            row = self._conn.execute(
                "SELECT retracted FROM shard_ledger WHERE batch_id = ? AND shard_id = ?",
                (batch_id, shard_id),
            ).fetchone()
            if row is None:
                raise ShardRetractionError(f"Shard {shard_id} not found in batch {batch_id}")
            if int(row["retracted"]) == 1:
                raise ShardRetractionError(f"Shard {shard_id} in batch {batch_id} already retracted")

            self._conn.execute(
                "UPDATE shard_ledger SET retracted = 1 WHERE batch_id = ? AND shard_id = ?",
                (batch_id, shard_id),
            )
            active_rows = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE batch_id = ? AND retracted = 0 ORDER BY shard_id",
                (batch_id,),
            ).fetchall()
            net_active = sum(int(r["active_count"]) for r in active_rows)
            net_w = float(sum(Decimal(str(r["weight_sum"])) for r in active_rows))
            net_wd = float(sum(Decimal(str(r["weighted_delta_sum"])) for r in active_rows))
            net_m2 = float(sum(Decimal(str(r["m2_sum"])) for r in active_rows))
            net_flux = float(sum(Decimal(str(r["flux_sum"])) for r in active_rows))
            new_rev = cur_rev + 1
            new_status = "PARTIAL_RETRACTED" if active_rows else "FULLY_RETRACTED"
            self._conn.execute(
                """
                UPDATE batch_commits
                SET lock_rev = ?, active_count = ?, net_weight_sum = ?,
                    net_weighted_delta = ?, net_m2 = ?, net_flux_sum = ?, status = ?
                WHERE batch_id = ?
                """,
                (new_rev, net_active, net_w, net_wd, net_m2, net_flux, new_status, batch_id),
            )
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, updated_at = ? WHERE id = 1",
                (new_rev, now),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_batch_summary(batch_id)

    def rollback_rule_version(
        self,
        *,
        target_version: str,
        expected_lock_rev: int,
        reason: str = "manual-rollback",
    ) -> KilnRuleSnapshot:
        """Atomically roll back active rule version and quarantine superseded epoch."""
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute(
                "SELECT lock_rev, active_version, epoch_token FROM ledger_meta WHERE id = 1"
            ).fetchone()
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"Rollback lock mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            target_row = self._conn.execute(
                "SELECT version_id FROM rule_versions WHERE version_id = ?", (target_version,)
            ).fetchone()
            if target_row is None:
                raise RuleVersionNotFoundError(f"Target version '{target_version}' not found")

            old_ver = str(meta["active_version"] or "none")
            old_epoch = str(meta["epoch_token"])
            self._conn.execute(
                "INSERT OR IGNORE INTO quarantined_epochs (epoch_token, rule_version, reason, quarantined_at) VALUES (?, ?, ?, ?)",
                (old_epoch, old_ver, reason, now),
            )
            new_rev = cur_rev + 1
            new_epoch = f"epoch-{new_rev}-{uuid.uuid4().hex[:8]}"
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, active_version = ?, epoch_token = ?, updated_at = ? WHERE id = 1",
                (new_rev, target_version, new_epoch, now),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_active_rule()

    def get_batch_summary(self, batch_id: str) -> BatchLedgerView:
        """Retrieve committed batch summary and shard ledger rows."""
        row = self._conn.execute(
            "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            raise LedgerError(f"Batch '{batch_id}' not found")
        shard_rows = self._conn.execute(
            "SELECT * FROM shard_ledger WHERE batch_id = ? ORDER BY shard_id", (batch_id,)
        ).fetchall()
        shards = tuple(
            ShardContribution(
                shard_id=str(s["shard_id"]),
                active_count=int(s["active_count"]),
                weight_sum=float(s["weight_sum"]),
                weighted_delta_sum=float(s["weighted_delta_sum"]),
                m2_sum=float(s["m2_sum"]),
                flux_sum=float(s["flux_sum"]),
                retracted=bool(s["retracted"]),
            )
            for s in shard_rows
        )
        net_w = float(row["net_weight_sum"])
        mean_delta = float(row["net_weighted_delta"]) / net_w if net_w > 0.0 else 0.0
        return BatchLedgerView(
            batch_id=str(row["batch_id"]),
            idempotency_key=str(row["idempotency_key"]),
            rule_version=str(row["rule_version"]),
            epoch_token=str(row["epoch_token"]),
            lock_rev=int(row["lock_rev"]),
            active_count=int(row["active_count"]),
            net_weight_sum=net_w,
            net_mean_delta=mean_delta,
            net_m2=float(row["net_m2"]),
            net_flux_sum=float(row["net_flux_sum"]),
            status=str(row["status"]),
            shards=shards,
        )

    def list_quarantined_epochs(self) -> list[dict[str, str]]:
        """List all quarantined epoch tokens from version switches or rollbacks."""
        rows = self._conn.execute(
            "SELECT epoch_token, rule_version, reason FROM quarantined_epochs ORDER BY quarantined_at"
        ).fetchall()
        return [
            {
                "epoch_token": str(r["epoch_token"]),
                "rule_version": str(r["rule_version"]),
                "reason": str(r["reason"]),
            }
            for r in rows
        ]
