"""Service for weight-normalized micro-batch gradient accumulation and clipping."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math

from silica_kiln_pad.kiln_ledger_wal.contracts import KilnRuleSnapshot
from silica_kiln_pad.quartz_flux_reduce.contracts import ZoneFluxAggregate

from .contracts import (
    AccumulatorState,
    GradStepResult,
    StaleAccumulatorError,
    ThermalGradError,
)

getcontext().prec = 34


class ThermalGradAccumService:
    """Accumulates zone thermal loss gradients across micro-batches with version binding."""

    def __init__(self, base_lr: float = 0.05) -> None:
        if base_lr <= 0.0:
            raise ThermalGradError("base_lr must be positive")
        self.base_lr = float(base_lr)

    @staticmethod
    def create_state(rule: KilnRuleSnapshot, step_index: int = 0) -> AccumulatorState:
        """Create a clean gradient accumulator bound to the given rule snapshot."""
        return AccumulatorState(
            rule_version=rule.version_id,
            epoch_token=rule.epoch_token,
            step_index=step_index,
        )

    @staticmethod
    def quarantine_stale_state(state: AccumulatorState, active_rule: KilnRuleSnapshot) -> bool:
        """Mark state quarantined if its rule version or epoch token mismatches active_rule."""
        if state.rule_version != active_rule.version_id or state.epoch_token != active_rule.epoch_token:
            state.quarantined = True
            return True
        return False

    def _verify_binding(self, state: AccumulatorState, rule: KilnRuleSnapshot) -> None:
        if state.quarantined:
            raise StaleAccumulatorError(
                f"Accumulator for ({state.rule_version}, {state.epoch_token}) is quarantined"
            )
        if state.rule_version != rule.version_id or state.epoch_token != rule.epoch_token:
            state.quarantined = True
            raise StaleAccumulatorError(
                f"Accumulator bound to ({state.rule_version}, {state.epoch_token}) "
                f"cannot accept rule ({rule.version_id}, {rule.epoch_token})"
            )

    def accumulate_aggregate(
        self,
        state: AccumulatorState,
        aggregate: ZoneFluxAggregate,
        rule: KilnRuleSnapshot,
    ) -> AccumulatorState:
        """Add an aggregate micro-batch into the weight-normalized gradient accumulator."""
        self._verify_binding(state, rule)
        if aggregate.rule_version != rule.version_id or aggregate.epoch_token != rule.epoch_token:
            state.quarantined = True
            raise StaleAccumulatorError(
                f"Aggregate epoch ({aggregate.rule_version}, {aggregate.epoch_token}) "
                f"mismatches active rule ({rule.version_id}, {rule.epoch_token})"
            )

        state.accum_micro_batches += 1
        if aggregate.active_count <= 0 or aggregate.weight_sum <= 0.0:
            return state

        state.total_active_count += aggregate.active_count
        w_tot = Decimal(str(state.total_weight_sum)) + Decimal(str(aggregate.weight_sum))
        state.total_weight_sum = float(w_tot)
        state.total_flux_sum = float(Decimal(str(state.total_flux_sum)) + Decimal(str(aggregate.flux_sum)))

        # Accumulate quadratic thermal loss: sum(w * (delta^2)) = m2 + w * mean_delta^2
        batch_loss_sum = Decimal(str(aggregate.m2_sum)) + Decimal(str(aggregate.weight_sum)) * (
            Decimal(str(aggregate.mean_delta)) ** 2
        )
        state.total_loss_weighted_sum = float(
            Decimal(str(state.total_loss_weighted_sum)) + batch_loss_sum
        )

        # Zone thermal loss gradient d/d(delta) [0.5 * delta^2] weighted by zone weight_sum
        for zone_id in sorted(aggregate.zone_summaries):
            zsum = aggregate.zone_summaries[zone_id]
            if zsum.active_count <= 0 or zsum.weight_sum <= 0.0:
                continue
            prev_g = Decimal(str(state.weighted_zone_grad_sums.get(zone_id, 0.0)))
            prev_w = Decimal(str(state.zone_weight_sums.get(zone_id, 0.0)))
            zg_contrib = Decimal(str(zsum.weight_sum)) * Decimal(str(zsum.mean_delta))
            state.weighted_zone_grad_sums[zone_id] = float(prev_g + zg_contrib)
            state.zone_weight_sums[zone_id] = float(prev_w + Decimal(str(zsum.weight_sum)))

        return state

    def finalize_step(
        self,
        state: AccumulatorState,
        rule: KilnRuleSnapshot,
        *,
        advance_step: bool = True,
    ) -> GradStepResult:
        """Normalize accumulated gradients, apply L2 norm clipping, and compute updates."""
        self._verify_binding(state, rule)
        effective_lr = self.base_lr * (rule.schedule_decay ** state.step_index)

        if state.total_active_count <= 0 or state.total_weight_sum <= 0.0:
            step_done = state.step_index
            if advance_step:
                state.step_index += 1
            return GradStepResult(
                rule_version=state.rule_version,
                epoch_token=state.epoch_token,
                step_index=step_done,
                accum_micro_batches=state.accum_micro_batches,
                total_active_count=0,
                total_weight_sum=0.0,
                mean_loss=0.0,
                raw_l2_norm=0.0,
                clipped_l2_norm=0.0,
                was_clipped=False,
                effective_lr=effective_lr,
                zone_gradients={},
                zone_updates={},
            )

        raw_grads: dict[str, float] = {}
        for zone_id in sorted(state.weighted_zone_grad_sums):
            zw = state.zone_weight_sums.get(zone_id, 0.0)
            if zw <= 0.0:
                raw_grads[zone_id] = 0.0
            else:
                raw_grads[zone_id] = float(
                    Decimal(str(state.weighted_zone_grad_sums[zone_id])) / Decimal(str(zw))
                )

        sq_norm = math.fsum(val * val for val in raw_grads.values())
        raw_norm = math.sqrt(sq_norm)
        clip_limit = max(1e-12, float(rule.grad_clip_norm))
        was_clipped = raw_norm > clip_limit
        clip_scale = (clip_limit / raw_norm) if was_clipped else 1.0

        clipped_grads = {zid: val * clip_scale for zid, val in raw_grads.items()}
        clipped_norm = math.sqrt(math.fsum(val * val for val in clipped_grads.values()))
        updates = {zid: -effective_lr * val for zid, val in clipped_grads.items()}
        mean_loss = float(
            Decimal(str(state.total_loss_weighted_sum)) / Decimal(str(state.total_weight_sum))
        )

        step_done = state.step_index
        micro_count = state.accum_micro_batches
        active_cnt = state.total_active_count
        weight_tot = state.total_weight_sum
        if advance_step:
            state.step_index += 1
            state.accum_micro_batches = 0
            state.total_active_count = 0
            state.total_weight_sum = 0.0
            state.weighted_zone_grad_sums.clear()
            state.zone_weight_sums.clear()
            state.total_loss_weighted_sum = 0.0
            state.total_flux_sum = 0.0

        return GradStepResult(
            rule_version=state.rule_version,
            epoch_token=state.epoch_token,
            step_index=step_done,
            accum_micro_batches=micro_count,
            total_active_count=active_cnt,
            total_weight_sum=weight_tot,
            mean_loss=mean_loss,
            raw_l2_norm=raw_norm,
            clipped_l2_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=effective_lr,
            zone_gradients=clipped_grads,
            zone_updates=updates,
        )
