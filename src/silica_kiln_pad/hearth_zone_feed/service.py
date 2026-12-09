"""Service for pusher-kiln telemetry ingestion, future-cycle fencing, and slicing."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable, Sequence

from .contracts import (
    CycleSlice,
    FeedIngestionSummary,
    FutureCycleFenceError,
    SlotRole,
    ZoneFeedError,
    ZoneTraySample,
    canonical_sample_key,
)


class HearthZoneFeedService:
    """Validates raw kiln tray telemetry, fences future cycles, and builds slices."""

    def __init__(self, fault_floor_c: float = -900.0, slots_per_push: int = 12) -> None:
        if slots_per_push <= 0:
            raise ZoneFeedError("slots_per_push must be positive")
        self.fault_floor_c = float(fault_floor_c)
        self.slots_per_push = int(slots_per_push)

    def normalize_sample(self, raw: ZoneTraySample | dict[str, object]) -> ZoneTraySample:
        """Coerce raw dictionary or contract instance into a canonical ZoneTraySample."""
        if isinstance(raw, ZoneTraySample):
            sample = raw
        elif isinstance(raw, dict):
            role_raw = raw.get("role", SlotRole.ACTIVE_QUARTZ.value)
            role = role_raw if isinstance(role_raw, SlotRole) else SlotRole(str(role_raw))
            temp_val = raw.get("temp_c")
            temp_c = None if temp_val is None else float(temp_val)
            sample = ZoneTraySample(
                sample_id=str(raw["sample_id"]),
                zone_id=str(raw["zone_id"]),
                shard_id=str(raw.get("shard_id", "shard-0")),
                cycle_id=int(raw["cycle_id"]),
                push_ts_sec=float(raw["push_ts_sec"]),
                tray_seq=int(raw.get("tray_seq", 0)),
                temp_c=temp_c,
                flux_mw=float(raw.get("flux_mw", 0.0)),
                tray_weight=float(raw.get("tray_weight", 1.0)),
                role=role,
                thermocouple_tag=str(raw.get("thermocouple_tag", "TC-0")),
            )
        else:
            raise ZoneFeedError(f"Unsupported sample payload type: {type(raw).__name__}")

        if not sample.sample_id.strip():
            raise ZoneFeedError("sample_id must be non-empty")
        if not sample.zone_id.strip():
            raise ZoneFeedError("zone_id must be non-empty")
        if sample.cycle_id < 0 or sample.tray_seq < 0:
            raise ZoneFeedError("cycle_id and tray_seq must be non-negative")
        return self._classify_sensor_fault(sample)

    def _classify_sensor_fault(self, sample: ZoneTraySample) -> ZoneTraySample:
        """Downgrade invalid/sentinel active readings into SENSOR_FAULT role."""
        if sample.role != SlotRole.ACTIVE_QUARTZ:
            return sample
        if sample.temp_c is None or not math.isfinite(sample.temp_c) or sample.temp_c <= self.fault_floor_c:
            return ZoneTraySample(
                sample_id=sample.sample_id,
                zone_id=sample.zone_id,
                shard_id=sample.shard_id,
                cycle_id=sample.cycle_id,
                push_ts_sec=sample.push_ts_sec,
                tray_seq=sample.tray_seq,
                temp_c=None,
                flux_mw=0.0,
                tray_weight=0.0,
                role=SlotRole.SENSOR_FAULT,
                thermocouple_tag=sample.thermocouple_tag,
            )
        if not (math.isfinite(sample.flux_mw) and math.isfinite(sample.tray_weight)) or sample.tray_weight <= 0.0:
            return ZoneTraySample(
                sample_id=sample.sample_id,
                zone_id=sample.zone_id,
                shard_id=sample.shard_id,
                cycle_id=sample.cycle_id,
                push_ts_sec=sample.push_ts_sec,
                tray_seq=sample.tray_seq,
                temp_c=sample.temp_c,
                flux_mw=0.0,
                tray_weight=0.0,
                role=SlotRole.SENSOR_FAULT,
                thermocouple_tag=sample.thermocouple_tag,
            )
        return sample

    def partition_by_cutoff(
        self,
        samples: Iterable[ZoneTraySample | dict[str, object]],
        cutoff_cycle: int,
        cutoff_ts_sec: float | None = None,
        *,
        strict_fence: bool = False,
    ) -> tuple[list[ZoneTraySample], list[ZoneTraySample]]:
        """Separate admitted samples from future-cycle / future-timestamp samples."""
        if cutoff_cycle < 0:
            raise ZoneFeedError("cutoff_cycle must be non-negative")
        admitted: list[ZoneTraySample] = []
        fenced: list[ZoneTraySample] = []
        for raw in samples:
            sample = self.normalize_sample(raw)
            is_future_cycle = sample.cycle_id > cutoff_cycle
            is_future_ts = cutoff_ts_sec is not None and sample.push_ts_sec > cutoff_ts_sec
            if is_future_cycle or is_future_ts:
                if strict_fence:
                    raise FutureCycleFenceError(
                        f"Sample {sample.sample_id} (cycle={sample.cycle_id}, ts={sample.push_ts_sec}) "
                        f"exceeds cutoff (cycle={cutoff_cycle}, ts={cutoff_ts_sec})"
                    )
                fenced.append(sample)
            else:
                admitted.append(sample)
        return admitted, fenced

    def slice_kiln_batches(
        self,
        samples: Iterable[ZoneTraySample | dict[str, object]],
        *,
        cutoff_cycle: int,
        cutoff_ts_sec: float | None = None,
        micro_batch_size: int | None = None,
        batch_sizes: Sequence[int] | None = None,
        canonicalize: bool = True,
        strict_fence: bool = False,
    ) -> FeedIngestionSummary:
        """Partition telemetry by cutoff and slice into deterministic micro-batches."""
        if micro_batch_size is not None and micro_batch_size <= 0:
            raise ZoneFeedError("micro_batch_size must be positive")
        if batch_sizes is not None and any(size <= 0 for size in batch_sizes):
            raise ZoneFeedError("All custom batch_sizes must be positive")

        admitted, fenced = self.partition_by_cutoff(
            samples,
            cutoff_cycle=cutoff_cycle,
            cutoff_ts_sec=cutoff_ts_sec,
            strict_fence=strict_fence,
        )
        ordered = sorted(admitted, key=canonical_sample_key) if canonicalize else list(admitted)

        chunks: list[list[ZoneTraySample]] = []
        if not ordered:
            chunks = []
        elif batch_sizes:
            cursor = 0
            sched_idx = 0
            while cursor < len(ordered):
                step = batch_sizes[sched_idx] if sched_idx < len(batch_sizes) else batch_sizes[-1]
                chunks.append(ordered[cursor : cursor + step])
                cursor += step
                sched_idx += 1
        elif micro_batch_size is None or micro_batch_size >= len(ordered):
            chunks = [ordered]
        else:
            for start in range(0, len(ordered), micro_batch_size):
                chunks.append(ordered[start : start + micro_batch_size])

        slices: list[CycleSlice] = []
        active_total = 0
        padded_total = 0
        fault_total = 0
        zone_counts: dict[str, int] = defaultdict(int)

        for idx, chunk in enumerate(chunks):
            active_slots = 0
            padded_slots = 0
            fault_slots = 0
            for item in chunk:
                if item.role == SlotRole.ACTIVE_QUARTZ:
                    active_slots += 1
                    zone_counts[item.zone_id] += 1
                elif item.role in (SlotRole.EMPTY_PUSHER, SlotRole.SPACER_CERAMIC):
                    padded_slots += 1
                else:
                    fault_slots += 1
            active_total += active_slots
            padded_total += padded_slots
            fault_total += fault_slots
            slices.append(
                CycleSlice(
                    slice_id=f"slice-{cutoff_cycle}-{idx:04d}",
                    batch_index=idx,
                    cutoff_cycle=cutoff_cycle,
                    cutoff_ts_sec=cutoff_ts_sec,
                    samples=tuple(chunk),
                    active_slots=active_slots,
                    padded_slots=padded_slots,
                    fault_slots=fault_slots,
                    fenced_future_slots=len(fenced) if idx == 0 else 0,
                )
            )

        return FeedIngestionSummary(
            cutoff_cycle=cutoff_cycle,
            cutoff_ts_sec=cutoff_ts_sec,
            total_input=len(admitted) + len(fenced),
            admitted_count=len(admitted),
            active_count=active_total,
            padded_count=padded_total,
            fault_count=fault_total,
            fenced_future_count=len(fenced),
            slices=tuple(slices),
            zone_counts=dict(sorted(zone_counts.items())),
        )

    def pad_push_frame(
        self,
        samples: Sequence[ZoneTraySample],
        *,
        zone_id: str,
        cycle_id: int,
        push_ts_sec: float,
        shard_id: str = "shard-pad",
        role: SlotRole = SlotRole.SPACER_CERAMIC,
        sentinel_temp_c: float | None = -9999.0,
    ) -> list[ZoneTraySample]:
        """Rectangularize a push car up to slots_per_push with inert spacer slots."""
        if role == SlotRole.ACTIVE_QUARTZ:
            raise ZoneFeedError("Padding role cannot be ACTIVE_QUARTZ")
        result = list(samples)
        next_seq = max((s.tray_seq for s in result), default=-1) + 1
        pad_needed = max(0, self.slots_per_push - len(result))
        for offset in range(pad_needed):
            seq = next_seq + offset
            result.append(
                ZoneTraySample(
                    sample_id=f"pad-{zone_id}-{cycle_id}-{seq}",
                    zone_id=zone_id,
                    shard_id=shard_id,
                    cycle_id=cycle_id,
                    push_ts_sec=push_ts_sec,
                    tray_seq=seq,
                    temp_c=sentinel_temp_c,
                    flux_mw=9999.0 if sentinel_temp_c is not None else 0.0,
                    tray_weight=0.0,
                    role=role,
                    thermocouple_tag="TC-PAD",
                )
            )
        return result
