"""Data contracts for crown-thermocouple drift gating and stale baseline fencing."""

from __future__ import annotations

from dataclasses import dataclass, field


class CrownBiasFenceError(RuntimeError):
    """Base error for crown-thermocouple drift gating and version checks."""


class StaleCrownBaselineError(CrownBiasFenceError):
    """Raised when a crown drift baseline belongs to a superseded or quarantined epoch."""


class FutureWindowBaselineError(CrownBiasFenceError):
    """Raised when a baseline update attempts to ingest cycles past window cutoff."""


@dataclass
class CrownBaselineState:
    """Version-bound crown-thermocouple EMA drift state across kiln zones."""

    rule_version: str
    epoch_token: str
    last_cutoff_cycle: int = 0
    zone_ema_delta: dict[str, float] = field(default_factory=dict)
    zone_peak_drift: dict[str, float] = field(default_factory=dict)
    observation_count: int = 0
    quarantined: bool = False

    def zone_snapshot(self, zone_id: str) -> dict[str, float]:
        """Return current EMA and peak drift metrics for a specific zone."""
        return {
            "ema_delta_c": self.zone_ema_delta.get(zone_id, 0.0),
            "peak_drift_c": self.zone_peak_drift.get(zone_id, 0.0),
        }


@dataclass(frozen=True, slots=True)
class ZoneDriftStatus:
    """Per-zone crown drift assessment and damping diagnostic."""

    zone_id: str
    raw_delta_c: float
    damped_delta_c: float
    ema_delta_c: float
    was_damped: bool
    exceeded_reject_band: bool


@dataclass(frozen=True, slots=True)
class CrownFenceDecision:
    """Verdict emitted by crown-thermocouple drift and outlier damping gate."""

    rule_version: str
    epoch_token: str
    approved: bool
    drift_alert: bool
    max_raw_drift_c: float
    damped_drift_c: float
    damped_zones: tuple[str, ...]
    zone_damped_deltas: dict[str, float]
    zone_statuses: dict[str, ZoneDriftStatus] = field(default_factory=dict)
    rationale: str = ""
