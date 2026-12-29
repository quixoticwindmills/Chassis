"""Analytical VRAM/RAM/n_ctx estimator and exact clamped llama-swap capacity calibration math."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from chassis.core.models import HardwareProfile, KvQuant, ModelArtifact, OffloadStrategy

if TYPE_CHECKING:
    from chassis.engines.registry import EngineRegistry

MIB = 1024 * 1024


@lru_cache(maxsize=1)
def _builtin_registry() -> EngineRegistry:
    from chassis.engines.registry import build_registry

    return build_registry()


@dataclass
class MemoryEstimate:
    weights_mib: int
    kv_cache_mib: int
    compute_overhead_mib: int
    estimated_vram_mib: int
    estimated_ram_mib: int
    fits_vram: bool
    fits_ram: bool
    kv_bytes_per_token: float


@dataclass
class CalibratedBudget:
    observed_peak_mib: int
    calibrated_mib: int
    pool_capacity_mib: int
    headroom_mib: int
    tight_headroom_warning: bool


def kv_bits_for_quant(
    quant_name: str,
    *,
    engine_component: str | None = None,
    registry: EngineRegistry | None = None,
) -> float:
    """Resolve KV bits per element from engine manifest metadata (with alias resolution)."""
    reg = registry or _builtin_registry()
    bits = reg.kv_bits_for_engine(quant_name, engine_component=engine_component)
    return bits if bits is not None else 8.5


def kv_bytes_per_token(
    artifact: ModelArtifact,
    kv_quant: KvQuant,
    *,
    engine_component: str | None = None,
    registry: EngineRegistry | None = None,
) -> float:
    """Compute exact KV cache bytes per context token (for parallel=1) from artifact headers.

    For hybrid linear-attention architectures (e.g. `nemochonk`, `nemotron_h_moe`) that expose
    `attention_layer_count` in metadata, only full-KV attention layers are counted.
    """
    attn_layers = artifact.metadata.get("attention_layer_count")
    if isinstance(attn_layers, int) and attn_layers > 0:
        n_layer = attn_layers
    else:
        n_layer = artifact.n_layer or 32
    n_head_kv = artifact.n_head_kv or 8
    head_dim = artifact.head_dim or 128
    bits_k = kv_bits_for_quant(kv_quant.k, engine_component=engine_component, registry=registry)
    bits_v = kv_bits_for_quant(kv_quant.v, engine_component=engine_component, registry=registry)
    return float(n_layer * n_head_kv * head_dim) * ((bits_k + bits_v) / 8.0)


def _effective_kv_tokens(artifact: ModelArtifact, n_ctx: int) -> float:
    """Adjust effective KV token count using parser-emitted `effective_kv_ratio` + `sliding_window`."""
    swa = artifact.metadata.get("sliding_window")
    ratio = artifact.metadata.get("effective_kv_ratio")
    if isinstance(ratio, (int, float)) and 0.0 < float(ratio) < 1.0:
        window = int(swa) if isinstance(swa, int) and swa > 0 else 2048
        if n_ctx > window:
            r = float(ratio)
            return r * n_ctx + (1.0 - r) * window
    # Backwards-compatibility fallback for pre-Phase-B cached metadata lacking effective_kv_ratio
    if (artifact.arch or "").lower() == "muse-glimmer":
        window = int(swa) if isinstance(swa, int) and swa > 0 else 2048
        if n_ctx > window:
            return 0.25 * n_ctx + 0.75 * window
    return float(n_ctx)


def estimate_memory_footprint(
    *,
    artifact: ModelArtifact,
    n_ctx: int,
    parallel: int = 1,
    kv_quant: KvQuant | None = None,
    offload_strategy: OffloadStrategy = "vram_only",
    target_vram_mib: int = 24576,
    target_ram_mib: int = 32768,
    moe_ram_mib: int | None = None,
    engine_component: str | None = None,
    registry: EngineRegistry | None = None,
) -> MemoryEstimate:
    """Estimate VRAM and Host RAM MiB for a candidate config configuration."""
    kvq = kv_quant or KvQuant()
    weights_mib = max(1, int(round(artifact.size_bytes / MIB)))
    bpt = kv_bytes_per_token(
        artifact, kvq, engine_component=engine_component, registry=registry
    )
    eff_tokens = _effective_kv_tokens(artifact, int(n_ctx))
    kv_mib = max(1, int(round((bpt * eff_tokens * max(1, int(parallel))) / MIB)))
    compute_overhead_mib = max(512, min(2048, int(round(weights_mib * 0.05)) + 384))

    if offload_strategy == "vram_only":
        est_vram = weights_mib + kv_mib + compute_overhead_mib
        est_ram = 512
    elif offload_strategy == "moe_ram_offload":
        if moe_ram_mib is not None and moe_ram_mib > 0:
            offloaded_ram = min(weights_mib, int(moe_ram_mib))
        else:
            excess = max(0, (weights_mib + kv_mib + compute_overhead_mib) - int(target_vram_mib * 0.92))
            offloaded_ram = min(int(weights_mib * 0.75), max(excess, int(weights_mib * 0.25)))
        est_vram = max(1024, weights_mib - offloaded_ram) + kv_mib + compute_overhead_mib
        est_ram = offloaded_ram + 1024
    else:
        hot_vram_weights = min(weights_mib, max(2048, int(target_vram_mib * 0.55)))
        est_vram = hot_vram_weights + kv_mib + compute_overhead_mib
        est_ram = min(max(2048, weights_mib - hot_vram_weights), int(target_ram_mib * 0.6))

    return MemoryEstimate(
        weights_mib=weights_mib,
        kv_cache_mib=kv_mib,
        compute_overhead_mib=compute_overhead_mib,
        estimated_vram_mib=est_vram,
        estimated_ram_mib=est_ram,
        fits_vram=est_vram <= target_vram_mib,
        fits_ram=est_ram <= target_ram_mib,
        kv_bytes_per_token=bpt,
    )


def estimate_max_n_ctx(
    *,
    artifact: ModelArtifact,
    target_vram_mib: int,
    parallel: int = 1,
    kv_quant: KvQuant | None = None,
    offload_strategy: OffloadStrategy = "vram_only",
    moe_ram_mib: int | None = None,
    engine_component: str | None = None,
    registry: EngineRegistry | None = None,
    min_ctx: int = 2048,
    max_ctx_cap: int = 262144,
) -> int:
    """Analytically seed maximum `n_ctx` that fits inside `target_vram_mib` for `parallel` configs."""
    kvq = kv_quant or KvQuant()
    weights_mib = max(1, int(round(artifact.size_bytes / MIB)))
    compute_overhead_mib = max(512, min(2048, int(round(weights_mib * 0.05)) + 384))

    if offload_strategy == "moe_ram_offload":
        if moe_ram_mib is not None and moe_ram_mib > 0:
            offloaded = min(weights_mib, int(moe_ram_mib))
        else:
            excess = max(0, (weights_mib + compute_overhead_mib) - int(target_vram_mib * 0.92))
            offloaded = min(int(weights_mib * 0.75), max(excess, int(weights_mib * 0.25)))
        resident_weights_mib = max(1024, weights_mib - offloaded)
    elif offload_strategy == "tiered_ssd_offload":
        resident_weights_mib = min(weights_mib, max(2048, int(target_vram_mib * 0.55)))
    else:
        resident_weights_mib = weights_mib

    available_kv_mib = target_vram_mib - resident_weights_mib - compute_overhead_mib
    if available_kv_mib <= 0:
        return min_ctx

    bpt = kv_bytes_per_token(
        artifact, kvq, engine_component=engine_component, registry=registry
    ) * max(1, int(parallel))
    max_kv_bytes = available_kv_mib * MIB
    cap = min(max_ctx_cap, artifact.n_ctx_train or max_ctx_cap)
    if cap <= min_ctx:
        return min_ctx

    # Invert `_effective_kv_tokens()` via binary search so sliding-window/hybrid models
    # get accurate analytically seeded `n_ctx` values matching `estimate_memory_footprint()`.
    lo, hi = min_ctx, cap
    best = min_ctx
    while lo <= hi:
        mid = (lo + hi) // 2
        if _effective_kv_tokens(artifact, mid) * bpt <= max_kv_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return max(min_ctx, min(cap, (best // 1024) * 1024))


def compute_calibrated_capacity_mib(
    observed_peak_mib: int,
    pool_capacity_mib: int,
    *,
    margin_pct: int = 12,
) -> CalibratedBudget:
    """Exact clamped capacity formula from CONCEPT.md Section 5.

    calibrated_mib = min(observed_peak_mib + max(512, round(observed_peak_mib * margin_pct / 100)), pool_capacity_mib)
    Sets `tight_headroom_warning = True` when `pool_capacity_mib - observed_peak_mib < 512`.
    """
    peak = max(1, int(observed_peak_mib))
    ceiling = max(1, int(pool_capacity_mib))
    margin = max(512, round(peak * (margin_pct / 100.0)))
    calibrated = min(peak + margin, ceiling)
    headroom = ceiling - peak
    return CalibratedBudget(
        observed_peak_mib=peak,
        calibrated_mib=calibrated,
        pool_capacity_mib=ceiling,
        headroom_mib=headroom,
        tight_headroom_warning=headroom < 512,
    )


def total_target_vram_mib(hw: HardwareProfile, pool_names: list[str]) -> int:
    by_pool = {g.pool: g.vram_usable_mib for g in hw.gpus}
    return sum(by_pool.get(p, 0) for p in pool_names)
