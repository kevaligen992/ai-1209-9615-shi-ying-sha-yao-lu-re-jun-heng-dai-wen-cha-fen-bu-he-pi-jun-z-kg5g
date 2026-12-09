"""Service for multi-mode parity replay, fault injection, and memory benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from silica_kiln_pad.crown_bias_fence.contracts import StaleCrownBaselineError
from silica_kiln_pad.crown_bias_fence.service import CrownBiasFenceService
from silica_kiln_pad.hearth_zone_feed.contracts import SlotRole, ZoneTraySample
from silica_kiln_pad.hearth_zone_feed.service import HearthZoneFeedService
from silica_kiln_pad.kiln_ledger_wal.contracts import KilnRuleSnapshot
from silica_kiln_pad.kiln_ledger_wal.service import KilnLedgerWalService
from silica_kiln_pad.quartz_flux_reduce.service import QuartzFluxReduceService
from silica_kiln_pad.spacer_bay_isolator.service import SpacerBayIsolatorService
from silica_kiln_pad.thermal_grad_accum.contracts import StaleAccumulatorError
from silica_kiln_pad.thermal_grad_accum.service import ThermalGradAccumService

from .contracts import BenchProbeReport, FaultReplayReport, ParityCheckOutcome


class FluxPadReplayService:
    """Verifies numerical parity, isolation fences, rollback safety, and O(N) scaling."""

    def __init__(self) -> None:
        self.feed = HearthZoneFeedService(fault_floor_c=-900.0, slots_per_push=12)
        self.isolator = SpacerBayIsolatorService(fault_floor_c=-900.0, variance_floor=1e-12)
        self.reducer = QuartzFluxReduceService(variance_floor=1e-12)
        self.grad_accum = ThermalGradAccumService(base_lr=0.05)
        self.crown_gate = CrownBiasFenceService(ema_alpha=0.25)

    @staticmethod
    def build_synthetic_trays(
        count: int, *, seed: int = 42, include_padding: bool = True, max_cycle: int = 20
    ) -> list[ZoneTraySample]:
        """Generate deterministic multi-zone quartz kiln samples with optional spacer slots."""
        rng = random.Random(seed)
        zones = ("PREHEAT_A", "SOAK_B", "EQUIL_C", "COOL_D")
        base_temps = {"PREHEAT_A": 1120.0, "SOAK_B": 1480.0, "EQUIL_C": 1515.0, "COOL_D": 940.0}
        samples: list[ZoneTraySample] = []
        for idx in range(count):
            zone = zones[idx % len(zones)]
            shard = f"shard-{idx % 3}"
            cycle = (idx // 4) % max_cycle + 1
            seq = idx % 12
            if include_padding and idx % 7 == 5:
                role = SlotRole.EMPTY_PUSHER if idx % 2 == 0 else SlotRole.SPACER_CERAMIC
                samples.append(
                    ZoneTraySample(
                        sample_id=f"tray-{idx:05d}",
                        zone_id=zone,
                        shard_id=shard,
                        cycle_id=cycle,
                        push_ts_sec=1700000000.0 + cycle * 120.0,
                        tray_seq=seq,
                        temp_c=-9999.0 if idx % 14 == 5 else 25.0,
                        flux_mw=88888.0,
                        tray_weight=0.0,
                        role=role,
                    )
                )
                continue
            delta = rng.uniform(-6.5, 6.5)
            samples.append(
                ZoneTraySample(
                    sample_id=f"tray-{idx:05d}",
                    zone_id=zone,
                    shard_id=shard,
                    cycle_id=cycle,
                    push_ts_sec=1700000000.0 + cycle * 120.0,
                    tray_seq=seq,
                    temp_c=base_temps[zone] + delta,
                    flux_mw=420.0 + delta * 3.1,
                    tray_weight=rng.uniform(0.6, 1.8),
                    role=SlotRole.ACTIVE_QUARTZ,
                )
            )
        return samples

    def _run_pipeline(
        self,
        samples: Sequence[ZoneTraySample],
        rule: KilnRuleSnapshot,
        *,
        cutoff_cycle: int,
        micro_batch_size: int | None = None,
        batch_sizes: Sequence[int] | None = None,
    ) -> tuple[float, float, float, dict[str, float]]:
        summary = self.feed.slice_kiln_batches(
            samples,
            cutoff_cycle=cutoff_cycle,
            micro_batch_size=micro_batch_size,
            batch_sizes=batch_sizes,
        )
        aligned = self.isolator.isolate_many(summary.slices, rule)
        agg = self.reducer.reduce_slices(aligned)
        state = self.grad_accum.create_state(rule)
        for sl in aligned:
            sub_agg = self.reducer.reduce_slices([sl])
            self.grad_accum.accumulate_aggregate(state, sub_agg, rule)
        grad = self.grad_accum.finalize_step(state, rule)
        return agg.mean_delta, agg.variance, agg.flux_sum, grad.zone_gradients

    def run_fault_replay(self, *, seed: int = 9615) -> FaultReplayReport:
        """Execute full parity, isolation, extreme-scale, and rollback checks."""
        ledger = KilnLedgerWalService(":memory:")
        try:
            targets = {"PREHEAT_A": 1120.0, "SOAK_B": 1480.0, "EQUIL_C": 1515.0, "COOL_D": 940.0}
            scales = {"PREHEAT_A": 1.0, "SOAK_B": 1.25, "EQUIL_C": 1.4, "COOL_D": 0.85}
            v1 = ledger.register_rule_version("v1.0", zone_targets=targets, zone_scales=scales)

            trays = self.build_synthetic_trays(32, seed=seed, include_padding=True, max_cycle=12)
            ref_mean, ref_var, ref_flux, ref_grads = self._run_pipeline(
                trays, v1, cutoff_cycle=12, micro_batch_size=None
            )

            # 1. Five-way batching & shuffle parity
            single_res = self._run_pipeline(trays, v1, cutoff_cycle=12, micro_batch_size=1)
            uneven_res = self._run_pipeline(trays, v1, cutoff_cycle=12, batch_sizes=(1, 3, 5, 2, 7))
            rng = random.Random(seed + 1)
            shuffled = list(trays)
            rng.shuffle(shuffled)
            shuf_res = self._run_pipeline(shuffled, v1, cutoff_cycle=12, micro_batch_size=5)

            diffs = []
            for res in (single_res, uneven_res, shuf_res):
                diffs.extend([abs(res[0] - ref_mean), abs(res[1] - ref_var), abs(res[2] - ref_flux)])
                for z in ref_grads:
                    diffs.append(abs(res[3].get(z, 0.0) - ref_grads[z]))
            max_parity_diff = max(diffs, default=0.0)
            checks = [
                ParityCheckOutcome(
                    check_name="five_mode_batch_and_shuffle_parity",
                    passed=max_parity_diff <= 1e-12,
                    max_diff=max_parity_diff,
                    tolerance=1e-12,
                    details="full vs single-item vs uneven micro-batch vs shuffled order",
                )
            ]

            # 2. Padding & fault sentinel strict zero-contribution
            active_only = [t for t in trays if t.role == SlotRole.ACTIVE_QUARTZ]
            act_res = self._run_pipeline(active_only, v1, cutoff_cycle=12, micro_batch_size=4)
            pad_diff = max(
                abs(act_res[0] - ref_mean),
                abs(act_res[1] - ref_var),
                abs(act_res[2] - ref_flux),
            )
            checks.append(
                ParityCheckOutcome(
                    check_name="spacer_and_fault_zero_contribution",
                    passed=pad_diff <= 1e-12,
                    max_diff=pad_diff,
                    tolerance=1e-12,
                    details="active-only vs padded with EMPTY_PUSHER/SPACER_CERAMIC/-9999",
                )
            )

            # 3. Future-cycle fence isolation
            future_trays = list(trays) + [
                ZoneTraySample(
                    sample_id="future-spike-1",
                    zone_id="SOAK_B",
                    shard_id="shard-0",
                    cycle_id=99,
                    push_ts_sec=1900000000.0,
                    tray_seq=0,
                    temp_c=2300.0,
                    flux_mw=999999.0,
                    tray_weight=10.0,
                    role=SlotRole.ACTIVE_QUARTZ,
                )
            ]
            fut_res = self._run_pipeline(future_trays, v1, cutoff_cycle=12, micro_batch_size=6)
            fut_diff = max(abs(fut_res[0] - ref_mean), abs(fut_res[1] - ref_var), abs(fut_res[2] - ref_flux))
            checks.append(
                ParityCheckOutcome(
                    check_name="future_cycle_window_fence",
                    passed=fut_diff <= 1e-12,
                    max_diff=fut_diff,
                    tolerance=1e-12,
                    details="future cycle_id=99 isolated from cutoff_cycle=12",
                )
            )

            # 4. Large-offset cancellation & zero-variance guard
            const_rule = ledger.register_rule_version(
                "v-offset",
                zone_targets={"SOAK_B": 1e9},
                zone_scales={"SOAK_B": 1.0},
            )
            const_trays = [
                ZoneTraySample(
                    sample_id=f"c-{i}",
                    zone_id="SOAK_B",
                    shard_id="shard-0",
                    cycle_id=1,
                    push_ts_sec=100.0,
                    tray_seq=i,
                    temp_c=1e9 + 0.25,
                    flux_mw=10.0,
                    tray_weight=1.0,
                )
                for i in range(6)
            ]
            c_mean, c_var, _, c_grads = self._run_pipeline(const_trays, const_rule, cutoff_cycle=2)
            cancel_err = abs(c_mean - 0.25) + abs(c_var)
            checks.append(
                ParityCheckOutcome(
                    check_name="large_offset_and_zero_variance_guard",
                    passed=math.isfinite(c_mean) and math.isfinite(c_var) and cancel_err <= 1e-9 and bool(c_grads),
                    max_diff=cancel_err,
                    tolerance=1e-9,
                    details="1e9 offset mean accuracy and zero-variance safe handling",
                )
            )

            # 5. Version rollback stale accumulator & crown baseline fence
            v1_b = ledger.rollback_rule_version(target_version="v1.0", expected_lock_rev=const_rule.lock_rev)
            stale_acc = self.grad_accum.create_state(v1_b)
            stale_base = self.crown_gate.create_baseline(v1_b, cutoff_cycle=12)
            v2 = ledger.register_rule_version("v2.0", zone_targets=targets, zone_scales=scales)
            blocked_acc = False
            try:
                self.grad_accum.finalize_step(stale_acc, v2)
            except StaleAccumulatorError:
                blocked_acc = True
            blocked_base = False
            try:
                sub = self.feed.slice_kiln_batches(trays[:4], cutoff_cycle=12)
                al = self.isolator.isolate_many(sub.slices, v2)
                agg2 = self.reducer.reduce_slices(al)
                st2 = self.grad_accum.create_state(v2)
                self.grad_accum.accumulate_aggregate(st2, agg2, v2)
                gr2 = self.grad_accum.finalize_step(st2, v2)
                self.crown_gate.evaluate_and_gate(
                    aggregate=agg2,
                    grad_step=gr2,
                    baseline=stale_base,
                    ledger=ledger,
                    window_cutoff_cycle=12,
                    batch_max_cycle=12,
                )
            except StaleCrownBaselineError:
                blocked_base = True
            checks.append(
                ParityCheckOutcome(
                    check_name="version_switch_stale_state_isolation",
                    passed=blocked_acc and blocked_base,
                    max_diff=0.0 if (blocked_acc and blocked_base) else 1.0,
                    tolerance=0.0,
                    details="stale accumulator and crown baseline rejected after epoch change",
                )
            )
            return FaultReplayReport(all_passed=all(c.passed for c in checks), seed=seed, checks=tuple(checks))
        finally:
            ledger.close()

    def run_bench(self, *, items: int = 2000, micro_batch_size: int = 32) -> BenchProbeReport:
        """Benchmark throughput and tracemalloc peak memory for O(N) scaling check."""
        rule = KilnRuleSnapshot(
            version_id="bench-v1",
            epoch_token="bench-epoch-1",
            lock_rev=1,
            zone_targets={"PREHEAT_A": 1120.0, "SOAK_B": 1480.0, "EQUIL_C": 1515.0, "COOL_D": 940.0},
            zone_scales={"PREHEAT_A": 1.0, "SOAK_B": 1.25, "EQUIL_C": 1.4, "COOL_D": 0.85},
        )
        samples = self.build_synthetic_trays(items, seed=17, include_padding=True, max_cycle=50)
        active_samples = [s for s in samples if s.role == SlotRole.ACTIVE_QUARTZ]

        tracemalloc.start()
        t0 = time.perf_counter()
        full_mean, full_var, _, _ = self._run_pipeline(
            samples, rule, cutoff_cycle=50, micro_batch_size=None
        )
        micro_mean, micro_var, _, _ = self._run_pipeline(
            samples, rule, cutoff_cycle=50, micro_batch_size=micro_batch_size
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        act_mean, act_var, _, _ = self._run_pipeline(
            active_samples, rule, cutoff_cycle=50, micro_batch_size=micro_batch_size
        )
        parity_diff = max(abs(full_mean - micro_mean), abs(full_var - micro_var))
        pad_leak = max(abs(act_mean - micro_mean), abs(act_var - micro_var))
        throughput = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        return BenchProbeReport(
            items=items,
            micro_batch_size=micro_batch_size,
            elapsed_ms=elapsed_ms,
            items_per_sec=throughput,
            peak_mem_kb=peak_bytes / 1024.0,
            bytes_per_item=peak_bytes / max(1, items),
            parity_max_diff=parity_diff,
            padding_leak_delta=pad_leak,
        )
