"""Data contracts for spacer-bay masking and zone thermal differential scaling."""

from __future__ import annotations

from dataclasses import dataclass, field


class BayIsolatorError(ValueError):
    """Raised when isolation or differential scaling encounters invalid bounds."""


@dataclass(frozen=True, slots=True)
class AlignedTrayPoint:
    """Scaled and masked thermal telemetry point for a single tray slot."""

    sample_id: str
    zone_id: str
    shard_id: str
    cycle_id: int
    tray_seq: int
    is_active: bool
    effective_weight: float
    scaled_delta: float
    shifted_flux: float
    normalized_z: float
    thermal_attention: float
    raw_role: str


@dataclass(frozen=True, slots=True)
class ZoneIsolationStats:
    """Zone-level alignment telemetry excluding all padded and faulted bays."""

    zone_id: str
    active_count: int
    masked_count: int
    weight_sum: float
    mean_delta: float
    variance: float
    constant_zone: bool
    empty_active_bay: bool
    min_delta: float | None = None
    max_delta: float | None = None


@dataclass(frozen=True, slots=True)
class AlignedSliceResult:
    """Output of isolating and scaling a CycleSlice under a specific rule snapshot."""

    slice_id: str
    rule_version: str
    epoch_token: str
    points: tuple[AlignedTrayPoint, ...]
    active_count: int
    masked_count: int
    weight_sum: float
    mean_delta: float
    variance: float
    constant_zone: bool
    empty_active_bay: bool
    zone_stats: dict[str, ZoneIsolationStats] = field(default_factory=dict)
