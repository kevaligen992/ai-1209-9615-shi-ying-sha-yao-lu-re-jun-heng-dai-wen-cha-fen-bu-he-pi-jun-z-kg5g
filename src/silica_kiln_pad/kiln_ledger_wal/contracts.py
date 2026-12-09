"""Data contracts for SQLite WAL rule versioning, commits, and shard retraction."""

from __future__ import annotations

from dataclasses import dataclass, field


class LedgerError(RuntimeError):
    """Base error for kiln ledger persistence and concurrency violations."""


class OptimisticLockConflictError(LedgerError):
    """Raised when expected_lock_rev does not match current ledger lock_rev."""


class IdempotencyPayloadConflictError(LedgerError):
    """Raised when an idempotency_key is reused with a different payload digest."""


class RuleVersionNotFoundError(LedgerError):
    """Raised when a requested calibration rule version does not exist."""


class StaleRuleEpochError(LedgerError):
    """Raised when an operation uses a superseded or quarantined rule epoch."""


class ShardRetractionError(LedgerError):
    """Raised when shard retraction targets a missing or already retracted shard."""


@dataclass(frozen=True, slots=True)
class KilnRuleSnapshot:
    """Immutable snapshot of the active kiln thermal equilibrium calibration rule."""

    version_id: str
    epoch_token: str
    lock_rev: int
    zone_targets: dict[str, float]
    zone_scales: dict[str, float]
    grad_clip_norm: float = 8.0
    schedule_decay: float = 0.92
    crown_drift_threshold_c: float = 18.5
    outlier_damping_gamma: float = 0.35
    is_active: bool = True

    def target_for(self, zone_id: str) -> float:
        """Return target equilibrium temperature in Celsius for a kiln zone."""
        return float(self.zone_targets.get(zone_id, 1450.0))

    def scale_for(self, zone_id: str) -> float:
        """Return thermal sensitivity scaling factor for a kiln zone."""
        return float(self.zone_scales.get(zone_id, 1.0))


@dataclass(frozen=True, slots=True)
class ShardContribution:
    """Aggregated active contribution from a single collector shard for ledger commit."""

    shard_id: str
    active_count: int
    weight_sum: float
    weighted_delta_sum: float
    m2_sum: float
    flux_sum: float
    retracted: bool = False


@dataclass(frozen=True, slots=True)
class BatchCommitReceipt:
    """Receipt returned after committing or idempotently replaying a batch."""

    batch_id: str
    idempotency_key: str
    rule_version: str
    epoch_token: str
    lock_rev: int
    active_count: int
    net_weight_sum: float
    net_mean_delta: float
    net_flux_sum: float
    replayed: bool = False


@dataclass(frozen=True, slots=True)
class BatchLedgerView:
    """Full persisted ledger state for a committed batch and its shards."""

    batch_id: str
    idempotency_key: str
    rule_version: str
    epoch_token: str
    lock_rev: int
    active_count: int
    net_weight_sum: float
    net_mean_delta: float
    net_m2: float
    net_flux_sum: float
    status: str
    shards: tuple[ShardContribution, ...] = field(default_factory=tuple)
