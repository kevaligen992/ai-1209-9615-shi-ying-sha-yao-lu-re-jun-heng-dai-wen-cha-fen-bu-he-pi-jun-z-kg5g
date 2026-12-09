"""End-to-end orchestrator wiring kiln intake, isolation, reduction, gating, and WAL ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from silica_kiln_pad.crown_bias_fence.contracts import CrownBaselineState, CrownFenceDecision
from silica_kiln_pad.crown_bias_fence.service import CrownBiasFenceService
from silica_kiln_pad.flux_pad_replay.service import FluxPadReplayService
from silica_kiln_pad.hearth_zone_feed.contracts import ZoneTraySample
from silica_kiln_pad.hearth_zone_feed.service import HearthZoneFeedService
from silica_kiln_pad.kiln_ledger_wal.contracts import (
    BatchCommitReceipt,
    BatchLedgerView,
    KilnRuleSnapshot,
    RuleVersionNotFoundError,
)
from silica_kiln_pad.kiln_ledger_wal.service import KilnLedgerWalService
from silica_kiln_pad.quartz_flux_reduce.contracts import ZoneFluxAggregate
from silica_kiln_pad.quartz_flux_reduce.service import QuartzFluxReduceService
from silica_kiln_pad.spacer_bay_isolator.service import SpacerBayIsolatorService
from silica_kiln_pad.thermal_grad_accum.contracts import AccumulatorState
from silica_kiln_pad.thermal_grad_accum.service import ThermalGradAccumService


def _load_default_config() -> dict[str, Any]:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "default_rule_version": "v1.0",
        "slots_per_push": 12,
        "sensor_fault_floor_c": -900.0,
        "variance_floor": 1e-12,
        "grad_clip_norm": 8.0,
        "schedule_decay": 0.92,
        "crown_drift_threshold_c": 18.5,
        "outlier_damping_gamma": 0.35,
        "zones": {
            "PREHEAT_A": {"target_c": 1120.0, "scale_factor": 1.0},
            "SOAK_B": {"target_c": 1480.0, "scale_factor": 1.25},
            "EQUIL_C": {"target_c": 1515.0, "scale_factor": 1.4},
            "COOL_D": {"target_c": 940.0, "scale_factor": 0.85},
        },
    }


class KilnEvaluationCoordinator:
    """Coordinates all seven kiln evaluation subsystems under a unified WAL ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        cfg = _load_default_config()
        self.feed = HearthZoneFeedService(
            fault_floor_c=float(cfg.get("sensor_fault_floor_c", -900.0)),
            slots_per_push=int(cfg.get("slots_per_push", 12)),
        )
        self.isolator = SpacerBayIsolatorService(
            fault_floor_c=float(cfg.get("sensor_fault_floor_c", -900.0)),
            variance_floor=float(cfg.get("variance_floor", 1e-12)),
        )
        self.reducer = QuartzFluxReduceService(variance_floor=float(cfg.get("variance_floor", 1e-12)))
        self.grad_accum = ThermalGradAccumService(base_lr=0.05)
        self.crown_gate = CrownBiasFenceService(ema_alpha=0.25)
        self.ledger = KilnLedgerWalService(db_path=db_path)
        self.replay = FluxPadReplayService()

        try:
            active_rule = self.ledger.get_active_rule()
        except RuleVersionNotFoundError:
            zones = cfg.get("zones", {})
            targets = {z: float(meta["target_c"]) for z, meta in zones.items()}
            scales = {z: float(meta["scale_factor"]) for z, meta in zones.items()}
            active_rule = self.ledger.register_rule_version(
                str(cfg.get("default_rule_version", "v1.0")),
                zone_targets=targets,
                zone_scales=scales,
                grad_clip_norm=float(cfg.get("grad_clip_norm", 8.0)),
                schedule_decay=float(cfg.get("schedule_decay", 0.92)),
                crown_drift_threshold_c=float(cfg.get("crown_drift_threshold_c", 18.5)),
                outlier_damping_gamma=float(cfg.get("outlier_damping_gamma", 0.35)),
                activate=True,
            )

        self._accumulator: AccumulatorState = self.grad_accum.create_state(active_rule)
        self._baseline: CrownBaselineState = self.crown_gate.create_baseline(active_rule)

    def close(self) -> None:
        """Close the underlying SQLite WAL ledger."""
        self.ledger.close()

    def active_rule(self) -> KilnRuleSnapshot:
        """Return currently active calibration rule snapshot."""
        return self.ledger.get_active_rule()

    def register_rule(
        self,
        version_id: str,
        *,
        zone_targets: dict[str, float],
        zone_scales: dict[str, float],
        expected_lock_rev: int | None = None,
        activate: bool = True,
    ) -> KilnRuleSnapshot:
        """Register a new kiln rule version and reset downstream states if activated."""
        snap = self.ledger.register_rule_version(
            version_id,
            zone_targets=zone_targets,
            zone_scales=zone_scales,
            activate=activate,
            expected_lock_rev=expected_lock_rev,
        )
        if activate:
            self.grad_accum.quarantine_stale_state(self._accumulator, snap)
            self.crown_gate.isolate_stale_baseline(self._baseline, snap)
            self._accumulator = self.grad_accum.create_state(snap)
            self._baseline = self.crown_gate.create_baseline(snap, cutoff_cycle=self._baseline.last_cutoff_cycle)
        return snap

    def evaluate_and_commit(
        self,
        *,
        batch_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        samples: Iterable[ZoneTraySample | dict[str, object]],
        cutoff_cycle: int,
        cutoff_ts_sec: float | None = None,
        micro_batch_size: int | None = 8,
    ) -> dict[str, Any]:
        """Execute end-to-end batch intake, isolation, reduction, gating, and WAL commit."""
        rule = self.ledger.get_active_rule()
        self.grad_accum.quarantine_stale_state(self._accumulator, rule)
        if self._accumulator.quarantined:
            self._accumulator = self.grad_accum.create_state(rule)
        self.crown_gate.isolate_stale_baseline(self._baseline, rule)
        if self._baseline.quarantined:
            self._baseline = self.crown_gate.create_baseline(rule, cutoff_cycle=0)

        feed_summary = self.feed.slice_kiln_batches(
            samples,
            cutoff_cycle=cutoff_cycle,
            cutoff_ts_sec=cutoff_ts_sec,
            micro_batch_size=micro_batch_size,
        )
        aligned_slices = self.isolator.isolate_many(feed_summary.slices, rule)
        if aligned_slices:
            aggregate = self.reducer.reduce_slices(aligned_slices)
            for sl in aligned_slices:
                sub_agg = self.reducer.reduce_slices([sl])
                self.grad_accum.accumulate_aggregate(self._accumulator, sub_agg, rule)
        else:
            aggregate = ZoneFluxAggregate(
                rule_version=rule.version_id,
                epoch_token=rule.epoch_token,
                active_count=0,
                masked_count=feed_summary.padded_count + feed_summary.fault_count,
                weight_sum=0.0,
                mean_delta=0.0,
                variance=0.0,
                m2_sum=0.0,
                flux_sum=0.0,
                min_delta=None,
                max_delta=None,
            )

        grad_step = self.grad_accum.finalize_step(self._accumulator, rule)
        batch_max_cycle = max(
            (pt.cycle_id for sl in aligned_slices for pt in sl.points if pt.is_active),
            default=cutoff_cycle,
        )
        decision: CrownFenceDecision = self.crown_gate.evaluate_and_gate(
            aggregate=aggregate,
            grad_step=grad_step,
            baseline=self._baseline,
            ledger=self.ledger,
            window_cutoff_cycle=cutoff_cycle,
            batch_max_cycle=batch_max_cycle,
        )

        shards = self.reducer.to_ledger_contributions(aggregate)
        receipt: BatchCommitReceipt = self.ledger.commit_batch(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            rule_version=rule.version_id,
            epoch_token=rule.epoch_token,
            shards=shards,
        )

        return {
            "batch_id": receipt.batch_id,
            "idempotency_key": receipt.idempotency_key,
            "replayed": receipt.replayed,
            "rule_version": receipt.rule_version,
            "epoch_token": receipt.epoch_token,
            "lock_rev": receipt.lock_rev,
            "active_count": aggregate.active_count,
            "padded_count": feed_summary.padded_count,
            "fault_count": feed_summary.fault_count,
            "fenced_future_count": feed_summary.fenced_future_count,
            "mean_delta": aggregate.mean_delta,
            "variance": aggregate.variance,
            "flux_sum": aggregate.flux_sum,
            "grad_l2_norm": grad_step.clipped_l2_norm,
            "crown_approved": decision.approved,
            "crown_drift_alert": decision.drift_alert,
            "crown_rationale": decision.rationale,
        }

    def rollback_rule(self, *, target_version: str, expected_lock_rev: int, reason: str = "operator-rollback") -> dict[str, Any]:
        """Roll back rule version and quarantine stale accumulator and crown baseline states."""
        restored = self.ledger.rollback_rule_version(
            target_version=target_version,
            expected_lock_rev=expected_lock_rev,
            reason=reason,
        )
        acc_quarantined = self.grad_accum.quarantine_stale_state(self._accumulator, restored)
        base_quarantined = self.crown_gate.isolate_stale_baseline(self._baseline, restored)
        self._accumulator = self.grad_accum.create_state(restored)
        self._baseline = self.crown_gate.create_baseline(restored, cutoff_cycle=0)
        return {
            "active_version": restored.version_id,
            "epoch_token": restored.epoch_token,
            "lock_rev": restored.lock_rev,
            "stale_accumulator_isolated": acc_quarantined,
            "stale_baseline_isolated": base_quarantined,
        }

    def retract_shard(self, *, batch_id: str, shard_id: str, expected_lock_rev: int) -> BatchLedgerView:
        """Retract a late/corrupted shard from a committed batch."""
        return self.ledger.retract_shard(
            batch_id=batch_id,
            shard_id=shard_id,
            expected_lock_rev=expected_lock_rev,
        )

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end diagnostic demonstration of evaluation, replay, and rollback."""
        v1 = self.active_rule()
        trays = self.replay.build_synthetic_trays(24, seed=9615, include_padding=True, max_cycle=6)
        first_commit = self.evaluate_and_commit(
            batch_id="kiln-batch-001",
            idempotency_key="idem-kiln-001",
            expected_lock_rev=v1.lock_rev,
            samples=trays,
            cutoff_cycle=6,
            micro_batch_size=5,
        )
        replay_commit = self.evaluate_and_commit(
            batch_id="kiln-batch-001",
            idempotency_key="idem-kiln-001",
            expected_lock_rev=first_commit["lock_rev"],
            samples=trays,
            cutoff_cycle=6,
            micro_batch_size=5,
        )
        v2 = self.register_rule(
            "v2.0",
            zone_targets={"PREHEAT_A": 1125.0, "SOAK_B": 1485.0, "EQUIL_C": 1520.0, "COOL_D": 942.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.3, "EQUIL_C": 1.45, "COOL_D": 0.9},
            expected_lock_rev=first_commit["lock_rev"],
        )
        rollback_info = self.rollback_rule(target_version="v1.0", expected_lock_rev=v2.lock_rev)
        retracted = self.retract_shard(
            batch_id="kiln-batch-001",
            shard_id="shard-2",
            expected_lock_rev=rollback_info["lock_rev"],
        )
        return {
            "wal_mode": self.ledger.wal_mode(),
            "first_commit": first_commit,
            "idempotent_replay": {
                "replayed": replay_commit["replayed"],
                "mean_delta": replay_commit["mean_delta"],
            },
            "rollback": rollback_info,
            "post_retract_status": retracted.status,
            "post_retract_active_count": retracted.active_count,
            "quarantined_epochs": len(self.ledger.list_quarantined_epochs()),
        }
