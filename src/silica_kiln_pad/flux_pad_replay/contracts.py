"""Data contracts for parity verification, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ParityCheckOutcome:
    """Result of a single numerical or isolation invariant verification."""

    check_name: str
    passed: bool
    max_diff: float
    tolerance: float
    details: str


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Aggregated diagnostic report across batching, padding, and rollback checks."""

    all_passed: bool
    seed: int
    checks: tuple[ParityCheckOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-friendly dictionary."""
        return {
            "all_passed": self.all_passed,
            "seed": self.seed,
            "checks": [
                {
                    "check_name": c.check_name,
                    "passed": c.passed,
                    "max_diff": c.max_diff,
                    "tolerance": c.tolerance,
                    "details": c.details,
                }
                for c in self.checks
            ],
        }


@dataclass(frozen=True, slots=True)
class BenchProbeReport:
    """Throughput and tracemalloc memory profile for O(N) scaling verification."""

    items: int
    micro_batch_size: int
    elapsed_ms: float
    items_per_sec: float
    peak_mem_kb: float
    bytes_per_item: float
    parity_max_diff: float
    padding_leak_delta: float

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark probe metrics into a JSON-friendly dictionary."""
        return {
            "items": self.items,
            "micro_batch_size": self.micro_batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 1),
            "peak_mem_kb": round(self.peak_mem_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "parity_max_diff": self.parity_max_diff,
            "padding_leak_delta": self.padding_leak_delta,
        }
