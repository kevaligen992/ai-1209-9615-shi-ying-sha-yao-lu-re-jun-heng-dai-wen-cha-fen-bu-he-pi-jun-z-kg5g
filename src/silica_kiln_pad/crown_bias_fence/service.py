"""Service for crown-thermocouple drift gating, outlier damping, and version fencing."""

from __future__ import annotations

import math

from silica_kiln_pad.kiln_ledger_wal.contracts import KilnRuleSnapshot
from silica_kiln_pad.kiln_ledger_wal.service import KilnLedgerWalService
from silica_kiln_pad.quartz_flux_reduce.contracts import ZoneFluxAggregate
from silica_kiln_pad.thermal_grad_accum.contracts import GradStepResult

from .contracts import (
    CrownBaselineState,
    CrownBiasFenceError,
    CrownFenceDecision,
    FutureWindowBaselineError,
    StaleCrownBaselineError,
    ZoneDriftStatus,
)


class CrownBiasFenceService:
    """Guards kiln commitments against thermocouple drift and stale calibration epochs."""

    def __init__(self, ema_alpha: float = 0.25, reject_multiplier: float = 2.2) -> None:
        if not (0.0 < ema_alpha <= 1.0):
            raise CrownBiasFenceError("ema_alpha must lie in (0, 1]")
        if reject_multiplier < 1.0:
            raise CrownBiasFenceError("reject_multiplier must be >= 1.0")
        self.ema_alpha = float(ema_alpha)
        self.reject_multiplier = float(reject_multiplier)

    @staticmethod
    def create_baseline(rule: KilnRuleSnapshot, cutoff_cycle: int = 0) -> CrownBaselineState:
        """Initialize a clean crown baseline bound to the active rule snapshot."""
        return CrownBaselineState(
            rule_version=rule.version_id,
            epoch_token=rule.epoch_token,
            last_cutoff_cycle=cutoff_cycle,
        )

    @staticmethod
    def isolate_stale_baseline(
        baseline: CrownBaselineState, active_rule: KilnRuleSnapshot
    ) -> bool:
        """Quarantine baseline when its rule_version or epoch_token is superseded."""
        if baseline.rule_version != active_rule.version_id or baseline.epoch_token != active_rule.epoch_token:
            baseline.quarantined = True
            return True
        return False

    def evaluate_and_gate(
        self,
        *,
        aggregate: ZoneFluxAggregate,
        grad_step: GradStepResult,
        baseline: CrownBaselineState,
        ledger: KilnLedgerWalService,
        window_cutoff_cycle: int,
        batch_max_cycle: int,
    ) -> CrownFenceDecision:
        """Verify rule epoch, fence future cycles, dampen outliers, and update EMA baseline."""
        active_rule = ledger.assert_current_epoch(aggregate.rule_version, aggregate.epoch_token)
        if grad_step.rule_version != active_rule.version_id or grad_step.epoch_token != active_rule.epoch_token:
            raise StaleCrownBaselineError(
                f"Gradient step epoch ({grad_step.rule_version}, {grad_step.epoch_token}) "
                f"is stale against ({active_rule.version_id}, {active_rule.epoch_token})"
            )
        if baseline.quarantined:
            raise StaleCrownBaselineError("Crown baseline state is quarantined after rule switch")
        if baseline.rule_version != active_rule.version_id or baseline.epoch_token != active_rule.epoch_token:
            baseline.quarantined = True
            raise StaleCrownBaselineError(
                f"Crown baseline bound to ({baseline.rule_version}, {baseline.epoch_token}) "
                f"cannot evaluate under ({active_rule.version_id}, {active_rule.epoch_token})"
            )
        if batch_max_cycle > window_cutoff_cycle:
            raise FutureWindowBaselineError(
                f"Batch cycle {batch_max_cycle} exceeds window cutoff {window_cutoff_cycle}"
            )

        if aggregate.active_count <= 0 or aggregate.weight_sum <= 0.0:
            baseline.last_cutoff_cycle = max(baseline.last_cutoff_cycle, window_cutoff_cycle)
            return CrownFenceDecision(
                rule_version=active_rule.version_id,
                epoch_token=active_rule.epoch_token,
                approved=True,
                drift_alert=False,
                max_raw_drift_c=0.0,
                damped_drift_c=0.0,
                damped_zones=(),
                zone_damped_deltas={},
                rationale="empty-active-batch-neutral-pass",
            )

        threshold = max(1e-6, float(active_rule.crown_drift_threshold_c))
        gamma = min(max(float(active_rule.outlier_damping_gamma), 0.05), 1.0)
        damped_zones: list[str] = []
        zone_damped_deltas: dict[str, float] = {}
        zone_statuses: dict[str, ZoneDriftStatus] = {}
        max_raw_drift = 0.0
        max_damped_drift = 0.0
        reject_limit = threshold * self.reject_multiplier

        for zone_id in sorted(aggregate.zone_summaries):
            zsum = aggregate.zone_summaries[zone_id]
            if zsum.active_count <= 0:
                continue
            raw_delta = zsum.mean_delta
            abs_delta = abs(raw_delta)
            max_raw_drift = max(max_raw_drift, abs_delta)
            was_damped = abs_delta > threshold

            if was_damped:
                excess = abs_delta - threshold
                damped_mag = threshold + excess * gamma
                damped_val = math.copysign(damped_mag, raw_delta)
                damped_zones.append(zone_id)
            else:
                damped_val = raw_delta

            zone_damped_deltas[zone_id] = damped_val
            max_damped_drift = max(max_damped_drift, abs(damped_val))

            prev_ema = baseline.zone_ema_delta.get(zone_id, damped_val)
            next_ema = (1.0 - self.ema_alpha) * prev_ema + self.ema_alpha * damped_val
            baseline.zone_ema_delta[zone_id] = next_ema
            baseline.zone_peak_drift[zone_id] = max(
                baseline.zone_peak_drift.get(zone_id, 0.0), abs_delta
            )
            zone_statuses[zone_id] = ZoneDriftStatus(
                zone_id=zone_id,
                raw_delta_c=raw_delta,
                damped_delta_c=damped_val,
                ema_delta_c=next_ema,
                was_damped=was_damped,
                exceeded_reject_band=abs(damped_val) > reject_limit,
            )

        baseline.observation_count += 1
        baseline.last_cutoff_cycle = max(baseline.last_cutoff_cycle, window_cutoff_cycle)

        drift_alert = max_raw_drift > threshold
        approved = max_damped_drift <= reject_limit
        rationale = (
            "approved-within-crown-band"
            if not drift_alert
            else ("approved-with-outlier-damping" if approved else "rejected-excessive-crown-drift")
        )
        return CrownFenceDecision(
            rule_version=active_rule.version_id,
            epoch_token=active_rule.epoch_token,
            approved=approved,
            drift_alert=drift_alert,
            max_raw_drift_c=max_raw_drift,
            damped_drift_c=max_damped_drift,
            damped_zones=tuple(damped_zones),
            zone_damped_deltas=zone_damped_deltas,
            zone_statuses=zone_statuses,
            rationale=rationale,
        )

    @staticmethod
    def summarize_baseline(baseline: CrownBaselineState) -> dict[str, object]:
        """Build diagnostic summary of current crown baseline state."""
        return {
            "rule_version": baseline.rule_version,
            "epoch_token": baseline.epoch_token,
            "last_cutoff_cycle": baseline.last_cutoff_cycle,
            "observation_count": baseline.observation_count,
            "quarantined": baseline.quarantined,
            "zones": {
                zid: baseline.zone_snapshot(zid)
                for zid in sorted(baseline.zone_ema_delta)
            },
        }
