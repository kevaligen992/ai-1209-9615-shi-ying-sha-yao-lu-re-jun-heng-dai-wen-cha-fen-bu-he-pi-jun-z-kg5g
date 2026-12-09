"""Service for zero-contribution spacer-bay masking and centered differential scaling."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, getcontext
import math
from typing import Iterable

from silica_kiln_pad.hearth_zone_feed.contracts import CycleSlice, SlotRole, ZoneTraySample
from silica_kiln_pad.kiln_ledger_wal.contracts import KilnRuleSnapshot

from .contracts import (
    AlignedSliceResult,
    AlignedTrayPoint,
    BayIsolatorError,
    ZoneIsolationStats,
)

getcontext().prec = 34


class SpacerBayIsolatorService:
    """Masks empty/spacer/fault bays to zero and scales active thermal deltas."""

    def __init__(self, fault_floor_c: float = -900.0, variance_floor: float = 1e-12) -> None:
        if variance_floor <= 0.0:
            raise BayIsolatorError("variance_floor must be positive")
        self.fault_floor_c = float(fault_floor_c)
        self.variance_floor = float(variance_floor)

    def _is_active_slot(self, sample: ZoneTraySample) -> bool:
        return sample.role == SlotRole.ACTIVE_QUARTZ and sample.has_valid_reading(self.fault_floor_c)

    @staticmethod
    def _stable_softmax_weights(log_scores: list[float]) -> list[float]:
        """Compute normalized thermal attention weights immune to overflow/underflow."""
        if not log_scores:
            return []
        max_score = max(log_scores)
        if not math.isfinite(max_score):
            return [1.0 / len(log_scores)] * len(log_scores)
        shifted = [math.exp(max(min(score - max_score, 0.0), -700.0)) for score in log_scores]
        denom = math.fsum(shifted)
        if denom <= 0.0 or not math.isfinite(denom):
            return [1.0 / len(log_scores)] * len(log_scores)
        return [val / denom for val in shifted]

    def isolate_and_scale(
        self,
        cycle_slice: CycleSlice,
        rule: KilnRuleSnapshot,
        *,
        flux_datum: float = 0.0,
    ) -> AlignedSliceResult:
        """Mask non-active slots to zero and scale active zone deltas with Decimal precision."""
        samples = sorted(cycle_slice.samples, key=lambda s: s.canonical_key())
        active_indices: list[int] = []
        raw_deltas_dec: dict[int, Decimal] = {}
        weights_dec: dict[int, Decimal] = {}
        flux_dec: dict[int, Decimal] = {}
        log_scores: list[float] = []
        datum_dec = Decimal(str(flux_datum))

        for idx, sample in enumerate(samples):
            if not self._is_active_slot(sample):
                continue
            target_dec = Decimal(str(rule.target_for(sample.zone_id)))
            scale_dec = Decimal(str(rule.scale_for(sample.zone_id)))
            delta_dec = (Decimal(str(sample.temp_c)) - target_dec) * scale_dec
            w_dec = Decimal(str(sample.tray_weight))
            f_dec = Decimal(str(sample.flux_mw)) - datum_dec
            active_indices.append(idx)
            raw_deltas_dec[idx] = delta_dec
            weights_dec[idx] = w_dec
            flux_dec[idx] = f_dec
            log_scores.append(float(delta_dec))

        if not active_indices:
            zero_points = tuple(
                AlignedTrayPoint(
                    sample_id=s.sample_id,
                    zone_id=s.zone_id,
                    shard_id=s.shard_id,
                    cycle_id=s.cycle_id,
                    tray_seq=s.tray_seq,
                    is_active=False,
                    effective_weight=0.0,
                    scaled_delta=0.0,
                    shifted_flux=0.0,
                    normalized_z=0.0,
                    thermal_attention=0.0,
                    raw_role=s.role.value,
                )
                for s in samples
            )
            return AlignedSliceResult(
                slice_id=cycle_slice.slice_id,
                rule_version=rule.version_id,
                epoch_token=rule.epoch_token,
                points=zero_points,
                active_count=0,
                masked_count=len(samples),
                weight_sum=0.0,
                mean_delta=0.0,
                variance=0.0,
                constant_zone=True,
                empty_active_bay=True,
                zone_stats={},
            )

        # Anchor-shifted weighted mean and second central moment to prevent cancellation
        anchor_dec = raw_deltas_dec[active_indices[0]]
        total_w_dec = sum((weights_dec[i] for i in active_indices), Decimal("0"))
        shifted_sum_dec = sum(
            (weights_dec[i] * (raw_deltas_dec[i] - anchor_dec) for i in active_indices),
            Decimal("0"),
        )
        mean_shift_dec = shifted_sum_dec / total_w_dec
        mean_dec = anchor_dec + mean_shift_dec

        m2_dec = sum(
            (weights_dec[i] * ((raw_deltas_dec[i] - mean_dec) ** 2) for i in active_indices),
            Decimal("0"),
        )
        var_dec = m2_dec / total_w_dec
        var_float = float(var_dec)
        constant_zone = var_float <= self.variance_floor
        denom_std = Decimal("1") if constant_zone else var_dec.sqrt()

        attn_weights = self._stable_softmax_weights(log_scores)
        attn_by_idx = {idx: attn for idx, attn in zip(active_indices, attn_weights)}

        zone_buckets: dict[str, list[int]] = defaultdict(list)
        all_zone_names: set[str] = set()
        for idx, s in enumerate(samples):
            all_zone_names.add(s.zone_id)
            if idx in raw_deltas_dec:
                zone_buckets[s.zone_id].append(idx)

        points: list[AlignedTrayPoint] = []
        for idx, sample in enumerate(samples):
            if idx not in raw_deltas_dec:
                points.append(
                    AlignedTrayPoint(
                        sample_id=sample.sample_id,
                        zone_id=sample.zone_id,
                        shard_id=sample.shard_id,
                        cycle_id=sample.cycle_id,
                        tray_seq=sample.tray_seq,
                        is_active=False,
                        effective_weight=0.0,
                        scaled_delta=0.0,
                        shifted_flux=0.0,
                        normalized_z=0.0,
                        thermal_attention=0.0,
                        raw_role=sample.role.value,
                    )
                )
                continue
            d_dec = raw_deltas_dec[idx]
            z_val = 0.0 if constant_zone else float((d_dec - mean_dec) / denom_std)
            points.append(
                AlignedTrayPoint(
                    sample_id=sample.sample_id,
                    zone_id=sample.zone_id,
                    shard_id=sample.shard_id,
                    cycle_id=sample.cycle_id,
                    tray_seq=sample.tray_seq,
                    is_active=True,
                    effective_weight=float(weights_dec[idx]),
                    scaled_delta=float(d_dec),
                    shifted_flux=float(flux_dec[idx]),
                    normalized_z=z_val,
                    thermal_attention=attn_by_idx[idx],
                    raw_role=sample.role.value,
                )
            )

        zone_stats: dict[str, ZoneIsolationStats] = {}
        for z_name in sorted(all_zone_names):
            z_active = zone_buckets.get(z_name, [])
            z_total_slots = sum(1 for s in samples if s.zone_id == z_name)
            z_masked = z_total_slots - len(z_active)
            if not z_active:
                zone_stats[z_name] = ZoneIsolationStats(
                    zone_id=z_name,
                    active_count=0,
                    masked_count=z_masked,
                    weight_sum=0.0,
                    mean_delta=0.0,
                    variance=0.0,
                    constant_zone=True,
                    empty_active_bay=True,
                    min_delta=None,
                    max_delta=None,
                )
                continue
            zw_sum = sum((weights_dec[i] for i in z_active), Decimal("0"))
            z_anchor = raw_deltas_dec[z_active[0]]
            z_mean = z_anchor + sum(
                (weights_dec[i] * (raw_deltas_dec[i] - z_anchor) for i in z_active), Decimal("0")
            ) / zw_sum
            zm2 = sum(
                (weights_dec[i] * ((raw_deltas_dec[i] - z_mean) ** 2) for i in z_active), Decimal("0")
            )
            zvar = float(zm2 / zw_sum)
            z_deltas = [float(raw_deltas_dec[i]) for i in z_active]
            zone_stats[z_name] = ZoneIsolationStats(
                zone_id=z_name,
                active_count=len(z_active),
                masked_count=z_masked,
                weight_sum=float(zw_sum),
                mean_delta=float(z_mean),
                variance=0.0 if zvar <= self.variance_floor else zvar,
                constant_zone=zvar <= self.variance_floor,
                empty_active_bay=False,
                min_delta=min(z_deltas),
                max_delta=max(z_deltas),
            )

        return AlignedSliceResult(
            slice_id=cycle_slice.slice_id,
            rule_version=rule.version_id,
            epoch_token=rule.epoch_token,
            points=tuple(points),
            active_count=len(active_indices),
            masked_count=len(samples) - len(active_indices),
            weight_sum=float(total_w_dec),
            mean_delta=float(mean_dec),
            variance=0.0 if constant_zone else var_float,
            constant_zone=constant_zone,
            empty_active_bay=False,
            zone_stats=zone_stats,
        )

    def isolate_many(
        self,
        slices: Iterable[CycleSlice],
        rule: KilnRuleSnapshot,
        *,
        flux_datum: float = 0.0,
    ) -> list[AlignedSliceResult]:
        """Isolate and scale a sequence of micro-batch slices under one rule snapshot."""
        return [self.isolate_and_scale(s, rule, flux_datum=flux_datum) for s in slices]
