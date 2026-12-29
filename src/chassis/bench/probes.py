"""Deterministic Auto-Probes (Max-Context/Peak-VRAM/WDDM-Spillover, Fill-Curve) & Mode A/B Planners."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from chassis.bench.estimator import (
    compute_calibrated_capacity_mib,
    estimate_max_n_ctx,
    total_target_vram_mib,
)
from chassis.core.config_store import ConfigStore
from chassis.core.models import HardwareProfile, KvQuant, ModelArtifact, RunConfig

if TYPE_CHECKING:
    from chassis.engines.registry import EngineRegistry


@dataclass
class ProbeStepMeasurement:
    n_ctx: int
    succeeded: bool
    decode_tps: float = 0.0
    prefill_tps: float = 0.0
    peak_vram_by_pool: dict[str, int] = field(default_factory=dict)
    startup_host_rss_mib: int = 0
    post_prefill_host_rss_mib: int = 0
    load_flags: list[str] = field(default_factory=list)
    error_reason: str | None = None

    @property
    def host_rss_delta_mib(self) -> int:
        return max(0, self.post_prefill_host_rss_mib - self.startup_host_rss_mib)


@dataclass
class MaxContextProbeResult:
    analytical_seed_n_ctx: int
    best_n_ctx: int
    stop_reason: str  # "completed" | "engine_oom" | "vram_ceiling" | "wddm_rss_spillover" | "decode_cliff"
    observed_peak_mib: dict[str, int]
    calibrated_capacities_mib: dict[str, int]
    tight_headroom_warning: bool
    steps: list[ProbeStepMeasurement] = field(default_factory=list)
    concurrency: int = 1


@dataclass
class FillCurvePoint:
    fill_ratio: float
    prompt_tokens: int
    prefill_tps: float
    decode_tps: float
    ttft_ms: float
    peak_vram_mib: int = 0


DEFAULT_FILL_CURVE_RATIOS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)

StepEvaluator = Callable[[int], Awaitable[ProbeStepMeasurement]]
FillCurveEvaluator = Callable[[float, int], Awaitable[FillCurvePoint]]


async def run_fill_curve_probe(
    *,
    n_ctx: int,
    evaluator: FillCurveEvaluator,
    fill_ratios: list[float] | tuple[float, ...] | None = None,
    gen_tokens: int = 64,
) -> list[FillCurvePoint]:
    """Measure prefill, decode, TTFT, and peak VRAM across fractional context fill points."""
    ratios = list(fill_ratios) if fill_ratios else list(DEFAULT_FILL_CURVE_RATIOS)
    max_prompt = max(256, int(n_ctx) - max(0, int(gen_tokens)) - 16)
    points: list[FillCurvePoint] = []
    for raw_ratio in ratios:
        ratio = float(raw_ratio)
        if ratio <= 0.0 or ratio > 1.0:
            continue
        prompt_tokens = min(max_prompt, max(64, int(n_ctx * ratio)))
        points.append(await evaluator(ratio, prompt_tokens))
    return points


def _check_upper_bound_triggers(
    step: ProbeStepMeasurement,
    *,
    pool_ceilings: dict[str, int],
    kv_spill_tolerance_mib: int,
    prev_decode_tps: float | None,
    decode_cliff_pct: float = 35.0,
) -> str | None:
    """Evaluate all 4 upper-bound stop triggers from CONCEPT.md Section 5."""
    # 1. Engine OOM / non-zero exit
    if not step.succeeded:
        return "engine_oom"

    # 2. NVML process VRAM crossing target GPU pool ceiling
    for pool, peak_mib in step.peak_vram_by_pool.items():
        ceiling = pool_ceilings.get(pool)
        if ceiling is not None and peak_mib > ceiling:
            return "vram_ceiling"

    # 3. Post-prefill anonymous host RSS delta exceeding KV-spill tolerance (WDDM sysmem fallback)
    if step.host_rss_delta_mib > kv_spill_tolerance_mib:
        return "wddm_rss_spillover"

    # 4. Sudden decode throughput cliff (>35-40% drop vs prior context step)
    if prev_decode_tps is not None and prev_decode_tps > 0 and step.decode_tps > 0:
        drop_pct = ((prev_decode_tps - step.decode_tps) / prev_decode_tps) * 100.0
        if drop_pct >= decode_cliff_pct:
            return "decode_cliff"

    return None


def write_calibrated_capacities_to_config(
    *,
    config: RunConfig,
    observed_peak_mib: dict[str, int],
    hw: HardwareProfile,
    config_store: ConfigStore | None = None,
    exclusive_gpu_pool: bool = False,
) -> tuple[dict[str, int], bool]:
    """Apply exact clamped capacity formula per pool and write back into `config` + `configs.d/*.yaml`."""
    ceilings: dict[str, int] = {g.pool: g.vram_usable_mib for g in hw.gpus}
    ceilings["ram"] = hw.host_memory.ram_usable_mib

    calibrated: dict[str, int] = {}
    any_tight = False
    for pool, peak in observed_peak_mib.items():
        ceiling = ceilings.get(pool, max(peak, 1))
        budget = compute_calibrated_capacity_mib(
            observed_peak_mib=peak,
            pool_capacity_mib=ceiling,
            margin_pct=config.placement.calibration_margin_pct,
        )
        calibrated[pool] = ceiling if (exclusive_gpu_pool and pool != "ram" and ceiling > 0) else budget.calibrated_mib
        if budget.tight_headroom_warning:
            any_tight = True
    if exclusive_gpu_pool:
        for binding in config.placement.gpus:
            ceiling = ceilings.get(binding.pool)
            if ceiling is not None and ceiling > 0:
                calibrated[binding.pool] = ceiling

    config.placement.observed_peak_mib = {k: int(v) for k, v in observed_peak_mib.items()}
    config.placement.calibrated_capacities_mib = calibrated
    config.tight_headroom_warning = any_tight
    config.status = "ready"
    config.drift_reasons = []

    if config_store is not None:
        config_store.save_config(config)
    return calibrated, any_tight


async def run_max_context_probe(
    *,
    config: RunConfig,
    artifact: ModelArtifact,
    hw: HardwareProfile,
    evaluator: StepEvaluator,
    config_store: ConfigStore | None = None,
    registry: EngineRegistry | None = None,
    kv_spill_tolerance_mib: int = 1024,
    decode_cliff_pct: float = 35.0,
    exclusive_gpu_pool: bool = False,
    dynamic_kv_allocation: bool | None = None,
    concurrent_fill: Callable[[int], Awaitable[Any]] | None = None,
) -> MaxContextProbeResult:
    """Analytically seeded Max-Context & Peak-Memory finder jumping straight to ~85% and refining in 2-3 steps."""
    if dynamic_kv_allocation is None:
        try:
            dynamic_kv_allocation = bool(registry.get_manifest(config.engine_component).dynamic_kv_allocation) if registry else False
        except Exception:
            dynamic_kv_allocation = False
    probe_concurrency = max(1, int(config.runtime.parallel)) if dynamic_kv_allocation else 1
    _orig_evaluator = evaluator
    async def evaluator(n_ctx: int) -> ProbeStepMeasurement:  # type: ignore[no-redef]
        if dynamic_kv_allocation and concurrent_fill is not None and probe_concurrency > 1:
            await asyncio.gather(*(concurrent_fill(n_ctx) for _ in range(probe_concurrency)))
        return await _orig_evaluator(n_ctx)
    pools = [g.pool for g in config.placement.gpus]
    pool_ceilings = {g.pool: g.vram_usable_mib for g in hw.gpus if g.pool in pools}
    if pools:
        target_vram = total_target_vram_mib(hw, pools)
        target_memory_mib = target_vram if target_vram > 0 else max(1024, hw.host_memory.ram_usable_mib)
    else:
        # CPU-only config: size against usable host RAM budget (no hardcoded 24 GiB VRAM fallback).
        target_memory_mib = max(1024, hw.host_memory.ram_usable_mib)
    moe_ram = config.runtime.engine_config_overrides.get("moe_ram_mib")

    seed_ctx = estimate_max_n_ctx(
        artifact=artifact,
        target_vram_mib=target_memory_mib,
        parallel=config.runtime.parallel,
        kv_quant=config.runtime.kv_quant,
        offload_strategy=config.placement.offload_strategy,
        moe_ram_mib=int(moe_ram) if isinstance(moe_ram, int) else None,
        engine_component=config.engine_component,
        registry=registry,
    )
    # Jump straight to ~85% of analytical target, rounded to 1024 tokens
    first_try = max(2048, ((int(seed_ctx * 0.85)) // 1024) * 1024)
    step_up = max(first_try + 1024, (seed_ctx // 1024) * 1024)
    step_down = max(2048, ((int(first_try * 0.7)) // 1024) * 1024)

    steps: list[ProbeStepMeasurement] = []
    best_step: ProbeStepMeasurement | None = None
    stop_reason = "completed"

    # Step 1: 85% analytical target
    s1 = await evaluator(first_try)
    steps.append(s1)
    trig1 = _check_upper_bound_triggers(
        s1,
        pool_ceilings=pool_ceilings,
        kv_spill_tolerance_mib=kv_spill_tolerance_mib,
        prev_decode_tps=None,
        decode_cliff_pct=decode_cliff_pct,
    )

    if trig1 is None:
        best_step = s1
        # Step 2: refine upward toward 100% analytical seed
        if step_up > first_try:
            s2 = await evaluator(step_up)
            steps.append(s2)
            trig2 = _check_upper_bound_triggers(
                s2,
                pool_ceilings=pool_ceilings,
                kv_spill_tolerance_mib=kv_spill_tolerance_mib,
                prev_decode_tps=s1.decode_tps,
                decode_cliff_pct=decode_cliff_pct,
            )
            if trig2 is None:
                best_step = s2
                # Step 3: probe +15% beyond seed to confirm headroom ceiling (clamped to n_ctx_train)
                step_over = ((int(step_up * 1.15)) // 1024) * 1024
                if artifact.n_ctx_train and artifact.n_ctx_train > 0:
                    step_over = min(step_over, int(artifact.n_ctx_train))
                if step_over > step_up:
                    s3 = await evaluator(step_over)
                    steps.append(s3)
                    trig3 = _check_upper_bound_triggers(
                        s3,
                        pool_ceilings=pool_ceilings,
                        kv_spill_tolerance_mib=kv_spill_tolerance_mib,
                        prev_decode_tps=s2.decode_tps,
                        decode_cliff_pct=decode_cliff_pct,
                    )
                    if trig3 is None:
                        best_step = s3
                    else:
                        stop_reason = trig3
            else:
                stop_reason = trig2
    else:
        stop_reason = trig1
        # Step 2: back off to ~70% of first_try
        s2 = await evaluator(step_down)
        steps.append(s2)
        trig2 = _check_upper_bound_triggers(
            s2,
            pool_ceilings=pool_ceilings,
            kv_spill_tolerance_mib=kv_spill_tolerance_mib,
            prev_decode_tps=None,
            decode_cliff_pct=decode_cliff_pct,
        )
        if trig2 is None:
            best_step = s2
            # Step 3: midpoint refinement
            mid = (((step_down + first_try) // 2) // 1024) * 1024
            if mid > step_down:
                s3 = await evaluator(mid)
                steps.append(s3)
                trig3 = _check_upper_bound_triggers(
                    s3,
                    pool_ceilings=pool_ceilings,
                    kv_spill_tolerance_mib=kv_spill_tolerance_mib,
                    prev_decode_tps=s2.decode_tps,
                    decode_cliff_pct=decode_cliff_pct,
                )
                if trig3 is None:
                    best_step = s3
                else:
                    stop_reason = trig3

    observed_peak: dict[str, int] = {}
    if best_step is not None:
        observed_peak.update(best_step.peak_vram_by_pool)
        if best_step.post_prefill_host_rss_mib > 0 and config.placement.offload_strategy != "vram_only":
            observed_peak["ram"] = best_step.post_prefill_host_rss_mib

    best_n_ctx = best_step.n_ctx if best_step is not None else step_down
    config.runtime.n_ctx = best_n_ctx
    calibrated, tight_warn = (
        write_calibrated_capacities_to_config(
            config=config,
            observed_peak_mib=observed_peak,
            hw=hw,
            config_store=config_store,
            exclusive_gpu_pool=exclusive_gpu_pool,
        )
        if observed_peak
        else ({}, False)
    )

    return MaxContextProbeResult(
        analytical_seed_n_ctx=seed_ctx,
        best_n_ctx=best_n_ctx,
        stop_reason=stop_reason,
        observed_peak_mib=observed_peak,
        calibrated_capacities_mib=calibrated,
        tight_headroom_warning=tight_warn,
        steps=steps,
        concurrency=probe_concurrency,
    )


def plan_mode_a_trials(
    *,
    locked_n_ctx: int,
    parallel: int = 1,
    kv_quants: list[KvQuant] | None = None,
    fill_ratios: list[float] | None = None,
    flag_variants: list[dict[str, Any]] | None = None,
    power_limits_w: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Mode A (Target Context -> Max Speed): sweep runtime levers at locked `n_ctx`."""
    quants = kv_quants or [KvQuant(k="q8_0", v="q8_0")]
    fills = fill_ratios or [0.10, 0.50, 0.85]
    variants = flag_variants or [{}]
    powers: list[int | None] = list(power_limits_w) if power_limits_w else [None]

    plan: list[dict[str, Any]] = []
    for pwr in powers:
        for kvq in quants:
            for var in variants:
                for ratio in fills:
                    prompt_tokens = max(256, int(locked_n_ctx * ratio))
                    plan.append(
                        {
                            "n_ctx": int(locked_n_ctx),
                            "parallel": int(parallel),
                            "prompt_fill_tokens": prompt_tokens,
                            "fill_ratio": ratio,
                            "kv_quant_k": kvq.k,
                            "kv_quant_v": kvq.v,
                            "power_cap_w": pwr,
                            "flags": dict(var),
                        }
                    )
    return plan


def plan_mode_b_trials(
    *,
    context_tiers: list[int] | None = None,
    parallel: int = 1,
    kv_quant: KvQuant | None = None,
    fill_ratio: float = 0.75,
    min_decode_floor_pct: float = 85.0,
) -> list[dict[str, Any]]:
    """Mode B (Speed Floor -> Context Sweet Spot): step across context ladder at real prompt fill."""
    tiers = context_tiers or [8192, 16384, 32768, 65536, 131072]
    kvq = kv_quant or KvQuant(k="q8_0", v="q8_0")
    return [
        {
            "n_ctx": int(ctx),
            "parallel": int(parallel),
            "prompt_fill_tokens": max(256, int(ctx * fill_ratio)),
            "fill_ratio": fill_ratio,
            "kv_quant_k": kvq.k,
            "kv_quant_v": kvq.v,
            "power_cap_w": None,
            "min_decode_floor_pct": min_decode_floor_pct,
            "flags": {},
        }
        for ctx in tiers
    ]
