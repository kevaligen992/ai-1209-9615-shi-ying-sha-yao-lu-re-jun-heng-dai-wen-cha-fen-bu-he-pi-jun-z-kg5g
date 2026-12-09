"""Data contracts for deterministic multi-zone and multi-shard flux reduction."""

from __future__ import annotations

from dataclasses import dataclass, field


class FluxReduceError(ValueError):
    """Raised when reducing mismatched rule versions or invalid shard states."""


@dataclass(frozen=True, slots=True)
class PartialFluxState:
    """Associative partial reduction state for a zone or collector shard."""

    key_id: str
    rule_version: str
    epoch_token: str
    active_count: int
    masked_count: int
    weight_sum: float
    mean_delta: float
    m2_sum: float
    flux_sum: float
    min_delta: float | None = None
    max_delta: float | None = None
    weight_dec_str: str = "0"
    mean_dec_str: str = "0"
    m2_dec_str: str = "0"
    flux_dec_str: str = "0"
    canonical_order_key: tuple[str, int, int, str] = ("", 0, 0, "")

    @property
    def variance(self) -> float:
        """Return population variance across active slots (0.0 if empty)."""
        if self.active_count <= 0 or self.weight_sum <= 0.0:
            return 0.0
        return max(0.0, self.m2_sum / self.weight_sum)


@dataclass(frozen=True, slots=True)
class ZoneFluxSummary:
    """Per-zone reduced thermal equilibrium metrics."""

    zone_id: str
    active_count: int
    masked_count: int
    weight_sum: float
    mean_delta: float
    variance: float
    flux_sum: float
    min_delta: float | None
    max_delta: float | None


@dataclass(frozen=True, slots=True)
class ZoneFluxAggregate:
    """End-to-end reduced kiln thermal-flux aggregate across zones and shards."""

    rule_version: str
    epoch_token: str
    active_count: int
    masked_count: int
    weight_sum: float
    mean_delta: float
    variance: float
    m2_sum: float
    flux_sum: float
    min_delta: float | None
    max_delta: float | None
    zone_summaries: dict[str, ZoneFluxSummary] = field(default_factory=dict)
    shard_partials: tuple[PartialFluxState, ...] = field(default_factory=tuple)
