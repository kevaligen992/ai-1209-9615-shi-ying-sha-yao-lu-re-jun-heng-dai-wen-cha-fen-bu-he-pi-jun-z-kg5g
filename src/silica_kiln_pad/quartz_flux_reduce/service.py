"""Service for order-invariant cross-zone and cross-shard thermal reduction."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, getcontext
from typing import Iterable, Sequence

from silica_kiln_pad.kiln_ledger_wal.contracts import ShardContribution
from silica_kiln_pad.spacer_bay_isolator.contracts import AlignedSliceResult, AlignedTrayPoint

from .contracts import (
    FluxReduceError,
    PartialFluxState,
    ZoneFluxAggregate,
    ZoneFluxSummary,
)

getcontext().prec = 34


class QuartzFluxReduceService:
    """Reduces aligned tray slices into order-invariant zone and shard summaries."""

    def __init__(self, variance_floor: float = 1e-12) -> None:
        self.variance_floor = float(variance_floor)

    @staticmethod
    def empty_state(key_id: str, rule_version: str, epoch_token: str) -> PartialFluxState:
        """Create an identity neutral partial state for empty or all-padded shards."""
        return PartialFluxState(
            key_id=key_id,
            rule_version=rule_version,
            epoch_token=epoch_token,
            active_count=0,
            masked_count=0,
            weight_sum=0.0,
            mean_delta=0.0,
            m2_sum=0.0,
            flux_sum=0.0,
            min_delta=None,
            max_delta=None,
            weight_dec_str="0",
            mean_dec_str="0",
            m2_dec_str="0",
            flux_dec_str="0",
            canonical_order_key=("", 0, 0, key_id),
        )

    @staticmethod
    def _point_to_partial(key_id: str, rule_version: str, epoch_token: str, pt: AlignedTrayPoint) -> PartialFluxState:
        order_key = (pt.zone_id, pt.cycle_id, pt.tray_seq, pt.sample_id)
        if not pt.is_active or pt.effective_weight <= 0.0:
            return PartialFluxState(
                key_id=key_id,
                rule_version=rule_version,
                epoch_token=epoch_token,
                active_count=0,
                masked_count=1,
                weight_sum=0.0,
                mean_delta=0.0,
                m2_sum=0.0,
                flux_sum=0.0,
                min_delta=None,
                max_delta=None,
                weight_dec_str="0",
                mean_dec_str="0",
                m2_dec_str="0",
                flux_dec_str="0",
                canonical_order_key=order_key,
            )
        w_dec = Decimal(str(pt.effective_weight))
        d_dec = Decimal(str(pt.scaled_delta))
        f_dec = Decimal(str(pt.shifted_flux))
        return PartialFluxState(
            key_id=key_id,
            rule_version=rule_version,
            epoch_token=epoch_token,
            active_count=1,
            masked_count=0,
            weight_sum=float(w_dec),
            mean_delta=float(d_dec),
            m2_sum=0.0,
            flux_sum=float(f_dec),
            min_delta=pt.scaled_delta,
            max_delta=pt.scaled_delta,
            weight_dec_str=str(w_dec),
            mean_dec_str=str(d_dec),
            m2_dec_str="0",
            flux_dec_str=str(f_dec),
            canonical_order_key=order_key,
        )

    def combine_two(self, left: PartialFluxState, right: PartialFluxState) -> PartialFluxState:
        """Associatively combine two partial states using high-precision weighted moments."""
        if left.rule_version != right.rule_version or left.epoch_token != right.epoch_token:
            raise FluxReduceError(
                f"Cannot merge states across different epochs: "
                f"({left.rule_version}, {left.epoch_token}) vs ({right.rule_version}, {right.epoch_token})"
            )

        if left.active_count == 0 or Decimal(left.weight_dec_str) <= 0:
            return PartialFluxState(
                key_id=left.key_id,
                rule_version=right.rule_version,
                epoch_token=right.epoch_token,
                active_count=right.active_count,
                masked_count=left.masked_count + right.masked_count,
                weight_sum=right.weight_sum,
                mean_delta=right.mean_delta,
                m2_sum=right.m2_sum,
                flux_sum=right.flux_sum,
                min_delta=right.min_delta,
                max_delta=right.max_delta,
                weight_dec_str=right.weight_dec_str,
                mean_dec_str=right.mean_dec_str,
                m2_dec_str=right.m2_dec_str,
                flux_dec_str=right.flux_dec_str,
                canonical_order_key=min(left.canonical_order_key, right.canonical_order_key),
            )
        if right.active_count == 0 or Decimal(right.weight_dec_str) <= 0:
            return PartialFluxState(
                key_id=left.key_id,
                rule_version=left.rule_version,
                epoch_token=left.epoch_token,
                active_count=left.active_count,
                masked_count=left.masked_count + right.masked_count,
                weight_sum=left.weight_sum,
                mean_delta=left.mean_delta,
                m2_sum=left.m2_sum,
                flux_sum=left.flux_sum,
                min_delta=left.min_delta,
                max_delta=left.max_delta,
                weight_dec_str=left.weight_dec_str,
                mean_dec_str=left.mean_dec_str,
                m2_dec_str=left.m2_dec_str,
                flux_dec_str=left.flux_dec_str,
                canonical_order_key=min(left.canonical_order_key, right.canonical_order_key),
            )

        wa = Decimal(left.weight_dec_str)
        wb = Decimal(right.weight_dec_str)
        ma = Decimal(left.mean_dec_str)
        mb = Decimal(right.mean_dec_str)
        m2a = Decimal(left.m2_dec_str)
        m2b = Decimal(right.m2_dec_str)
        fa = Decimal(left.flux_dec_str)
        fb = Decimal(right.flux_dec_str)

        w_tot = wa + wb
        delta = mb - ma
        mean_tot = ma + delta * (wb / w_tot)
        m2_tot = m2a + m2b + (delta * delta) * (wa * wb / w_tot)
        flux_tot = fa + fb

        min_val = left.min_delta if right.min_delta is None else (
            right.min_delta if left.min_delta is None else min(left.min_delta, right.min_delta)
        )
        max_val = left.max_delta if right.max_delta is None else (
            right.max_delta if left.max_delta is None else max(left.max_delta, right.max_delta)
        )
        return PartialFluxState(
            key_id=left.key_id,
            rule_version=left.rule_version,
            epoch_token=left.epoch_token,
            active_count=left.active_count + right.active_count,
            masked_count=left.masked_count + right.masked_count,
            weight_sum=float(w_tot),
            mean_delta=float(mean_tot),
            m2_sum=float(m2_tot),
            flux_sum=float(flux_tot),
            min_delta=min_val,
            max_delta=max_val,
            weight_dec_str=str(w_tot),
            mean_dec_str=str(mean_tot),
            m2_dec_str=str(m2_tot),
            flux_dec_str=str(flux_tot),
            canonical_order_key=min(left.canonical_order_key, right.canonical_order_key),
        )

    def merge_partials(
        self, partials: Sequence[PartialFluxState], *, target_key: str = "global"
    ) -> PartialFluxState:
        """Merge an arbitrarily ordered sequence of partials deterministically."""
        if not partials:
            raise FluxReduceError("Cannot merge an empty list of partial states")
        ordered = sorted(
            partials,
            key=lambda p: (p.canonical_order_key, p.key_id),
        )
        acc = PartialFluxState(
            key_id=target_key,
            rule_version=ordered[0].rule_version,
            epoch_token=ordered[0].epoch_token,
            active_count=0,
            masked_count=0,
            weight_sum=0.0,
            mean_delta=0.0,
            m2_sum=0.0,
            flux_sum=0.0,
            weight_dec_str="0",
            mean_dec_str="0",
            m2_dec_str="0",
            flux_dec_str="0",
            canonical_order_key=ordered[0].canonical_order_key,
        )
        for part in ordered:
            acc = self.combine_two(acc, part)
        return acc

    def reduce_slices(self, slices: Iterable[AlignedSliceResult]) -> ZoneFluxAggregate:
        """Reduce aligned micro-batch slices into global, zone, and shard aggregates."""
        slice_list = list(slices)
        if not slice_list:
            raise FluxReduceError("reduce_slices requires at least one AlignedSliceResult")

        ref_ver = slice_list[0].rule_version
        ref_epoch = slice_list[0].epoch_token
        all_points: list[AlignedTrayPoint] = []
        for sl in slice_list:
            if sl.rule_version != ref_ver or sl.epoch_token != ref_epoch:
                raise FluxReduceError(
                    f"Slice epoch mismatch: ({sl.rule_version}, {sl.epoch_token}) != ({ref_ver}, {ref_epoch})"
                )
            all_points.extend(sl.points)

        ordered_points = sorted(
            all_points,
            key=lambda p: (p.zone_id, p.cycle_id, p.tray_seq, p.shard_id, p.sample_id),
        )

        by_zone: dict[str, list[PartialFluxState]] = defaultdict(list)
        by_shard: dict[str, list[PartialFluxState]] = defaultdict(list)
        for pt in ordered_points:
            by_zone[pt.zone_id].append(self._point_to_partial(pt.zone_id, ref_ver, ref_epoch, pt))
            by_shard[pt.shard_id].append(self._point_to_partial(pt.shard_id, ref_ver, ref_epoch, pt))

        shard_partials = tuple(
            self.merge_partials(by_shard[sid], target_key=sid)
            for sid in sorted(by_shard)
        )
        global_state = (
            self.merge_partials(shard_partials, target_key="global")
            if shard_partials
            else self.empty_state("global", ref_ver, ref_epoch)
        )

        zone_summaries: dict[str, ZoneFluxSummary] = {}
        for zid in sorted(by_zone):
            z_state = self.merge_partials(by_zone[zid], target_key=zid)
            z_var = 0.0 if z_state.variance <= self.variance_floor else z_state.variance
            zone_summaries[zid] = ZoneFluxSummary(
                zone_id=zid,
                active_count=z_state.active_count,
                masked_count=z_state.masked_count,
                weight_sum=z_state.weight_sum,
                mean_delta=z_state.mean_delta,
                variance=z_var,
                flux_sum=z_state.flux_sum,
                min_delta=z_state.min_delta,
                max_delta=z_state.max_delta,
            )

        global_var = 0.0 if global_state.variance <= self.variance_floor else global_state.variance
        return ZoneFluxAggregate(
            rule_version=ref_ver,
            epoch_token=ref_epoch,
            active_count=global_state.active_count,
            masked_count=global_state.masked_count,
            weight_sum=global_state.weight_sum,
            mean_delta=global_state.mean_delta,
            variance=global_var,
            m2_sum=global_state.m2_sum,
            flux_sum=global_state.flux_sum,
            min_delta=global_state.min_delta,
            max_delta=global_state.max_delta,
            zone_summaries=zone_summaries,
            shard_partials=shard_partials,
        )

    @staticmethod
    def to_ledger_contributions(aggregate: ZoneFluxAggregate) -> list[ShardContribution]:
        """Convert reduced shard partials into ledger commit shard payloads."""
        contributions: list[ShardContribution] = []
        for shard in aggregate.shard_partials:
            weighted_delta = float(Decimal(shard.weight_dec_str) * Decimal(shard.mean_dec_str))
            contributions.append(
                ShardContribution(
                    shard_id=shard.key_id,
                    active_count=shard.active_count,
                    weight_sum=shard.weight_sum,
                    weighted_delta_sum=weighted_delta,
                    m2_sum=shard.m2_sum,
                    flux_sum=shard.flux_sum,
                    retracted=False,
                )
            )
        return contributions
