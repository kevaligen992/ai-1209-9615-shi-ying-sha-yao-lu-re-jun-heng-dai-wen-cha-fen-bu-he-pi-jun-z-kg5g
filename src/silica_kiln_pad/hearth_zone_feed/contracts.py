"""Data contracts for pusher-kiln zone telemetry intake and slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class SlotRole(str, Enum):
    """Physical role of a tray slot on a continuous pusher-kiln car."""

    ACTIVE_QUARTZ = "ACTIVE_QUARTZ"
    EMPTY_PUSHER = "EMPTY_PUSHER"
    SPACER_CERAMIC = "SPACER_CERAMIC"
    SENSOR_FAULT = "SENSOR_FAULT"


class ZoneFeedError(ValueError):
    """Raised when telemetry records violate structural constraints."""


class FutureCycleFenceError(ZoneFeedError):
    """Raised when strict mode encounters samples beyond the active cutoff cycle."""


@dataclass(frozen=True, slots=True)
class ZoneTraySample:
    """Single pusher-kiln tray telemetry observation."""

    sample_id: str
    zone_id: str
    shard_id: str
    cycle_id: int
    push_ts_sec: float
    tray_seq: int
    temp_c: float | None
    flux_mw: float
    tray_weight: float = 1.0
    role: SlotRole = SlotRole.ACTIVE_QUARTZ
    thermocouple_tag: str = "TC-0"

    def canonical_key(self) -> tuple[str, int, int, str, str]:
        """Deterministic composite key for order-invariant processing."""
        return (self.zone_id, self.cycle_id, self.tray_seq, self.shard_id, self.sample_id)

    def is_padded_role(self) -> bool:
        """Return True when the slot is an empty pusher or ceramic spacer."""
        return self.role != SlotRole.ACTIVE_QUARTZ

    def has_valid_reading(self, fault_floor_c: float = -900.0) -> bool:
        """Check whether the temperature, flux, and weight represent active quartz."""
        if self.is_padded_role():
            return False
        if self.temp_c is None:
            return False
        if not (math.isfinite(self.temp_c) and math.isfinite(self.flux_mw) and math.isfinite(self.tray_weight)):
            return False
        if self.temp_c <= fault_floor_c:
            return False
        if self.tray_weight <= 0.0:
            return False
        return True


@dataclass(frozen=True, slots=True)
class CycleSlice:
    """Immutable micro-batch slice produced by zone intake."""

    slice_id: str
    batch_index: int
    cutoff_cycle: int
    cutoff_ts_sec: float | None
    samples: tuple[ZoneTraySample, ...]
    active_slots: int
    padded_slots: int
    fault_slots: int
    fenced_future_slots: int = 0


@dataclass(frozen=True, slots=True)
class FeedIngestionSummary:
    """Summary of an intake slicing operation across zones and shards."""

    cutoff_cycle: int
    cutoff_ts_sec: float | None
    total_input: int
    admitted_count: int
    active_count: int
    padded_count: int
    fault_count: int
    fenced_future_count: int
    slices: tuple[CycleSlice, ...] = field(default_factory=tuple)
    zone_counts: dict[str, int] = field(default_factory=dict)


def canonical_sample_key(sample: ZoneTraySample) -> tuple[str, int, int, str, str]:
    """Return canonical ordering key for a tray sample."""
    return sample.canonical_key()
