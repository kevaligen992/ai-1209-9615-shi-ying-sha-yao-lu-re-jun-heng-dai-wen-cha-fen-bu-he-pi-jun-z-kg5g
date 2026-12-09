"""Data contracts for version-bound kiln heat-loss gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field


class ThermalGradError(ValueError):
    """Base error for gradient accumulation and clipping."""


class StaleAccumulatorError(ThermalGradError):
    """Raised when an accumulator state is used under a superseded rule epoch."""


@dataclass
class AccumulatorState:
    """Mutable micro-batch gradient accumulator bound to a rule version and epoch."""

    rule_version: str
    epoch_token: str
    step_index: int = 0
    accum_micro_batches: int = 0
    total_active_count: int = 0
    total_weight_sum: float = 0.0
    weighted_zone_grad_sums: dict[str, float] = field(default_factory=dict)
    zone_weight_sums: dict[str, float] = field(default_factory=dict)
    total_loss_weighted_sum: float = 0.0
    total_flux_sum: float = 0.0
    quarantined: bool = False


@dataclass(frozen=True, slots=True)
class GradStepResult:
    """Finalized gradient step after normalization, norm clipping, and decay."""

    rule_version: str
    epoch_token: str
    step_index: int
    accum_micro_batches: int
    total_active_count: int
    total_weight_sum: float
    mean_loss: float
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    effective_lr: float
    zone_gradients: dict[str, float]
    zone_updates: dict[str, float]
