"""Analytical VRAM/RAM/n_ctx estimator and exact clamped llama-swap capacity calibration math."""

from __future__ import annotations

from dataclasses import dataclass

from chassis.core.models import HardwareProfile, KvQuant, ModelArtifact, OffloadStrategy

MIB = 1024 * 1024

# Approximate bits per KV cache element including quantization block metadata overhead
KV_BITS_PER_ELEMENT: dict[str, float] = {
    "f32": 32.0,
    "fp32": 32.0,
    "f16": 16.0,
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "sjkvarn8": 8.3,
    "int8": 8.2,
    "fp8": 8.0,
    "fp8_e4m3": 8.0,
    "q6_k": 6.6,
    "k8v5": 6.8,
    "sjkvarn6": 6.3,
    "k8v4": 6.2,
    "turbo6": 6.2,
    "tq6": 6.2,
    "q5_1": 5.8,
    "q5_0": 5.5,
    "sjkvarn5": 5.3,
    "turbo5": 5.2,
    "tq5": 5.2,
    "q4_1": 4.8,
    "q4_0": 4.5,
    "nvfp4": 4.5,
    "iq4_nl": 4.5,
    "sjkvarn4": 4.3,
    "turbo4": 4.2,
    "tq4": 4.2,
    "sjkvarn3": 3.3,
    "turbo3": 3.2,
    "tq3": 3.2,
    "sjkvarn2": 2.3,
    "turbo2": 2.2,
    "tq2": 2.2,
}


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


def kv_bits_for_quant(quant_name: str) -> float:
    return KV_BITS_PER_ELEMENT.get(quant_name.strip().lower(), 8.5)


def kv_bytes_per_token(artifact: ModelArtifact, kv_quant: KvQuant) -> float:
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
    bits_k = kv_bits_for_quant(kv_quant.k)
    bits_v = kv_bits_for_quant(kv_quant.v)
    return float(n_layer * n_head_kv * head_dim) * ((bits_k + bits_v) / 8.0)


def _effective_kv_tokens(artifact: ModelArtifact, n_ctx: int) -> float:
    """Adjust effective KV token count for sliding-window hybrid models like Muse Glimmer (3:1 SWA)."""
    arch = (artifact.arch or "").lower()
    swa = artifact.metadata.get("sliding_window")
    if arch == "muse-glimmer":
        window = int(swa) if isinstance(swa, int) and swa > 0 else 2048
        if n_ctx > window:
            # 3 local SWA layers + 1 global attention layer repeating pattern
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
) -> MemoryEstimate:
    """Estimate VRAM and Host RAM MiB for a candidate slot configuration."""
    kvq = kv_quant or KvQuant()
    weights_mib = max(1, int(round(artifact.size_bytes / MIB)))
    bpt = kv_bytes_per_token(artifact, kvq)
    eff_tokens = _effective_kv_tokens(artifact, int(n_ctx))
    kv_mib = max(1, int(round((bpt * eff_tokens * max(1, int(parallel))) / MIB)))
    compute_overhead_mib = max(512, min(2048, int(round(weights_mib * 0.05)) + 384))

    if offload_strategy == "vram_only":
        est_vram = weights_mib + kv_mib + compute_overhead_mib
        est_ram = 512
    elif offload_strategy == "moe_ram_offload":
        # MoE hybrid offload: keep attention/shared layers + KV in VRAM, spill routed experts to host RAM
        if moe_ram_mib is not None and moe_ram_mib > 0:
            offloaded_ram = min(weights_mib, int(moe_ram_mib))
        else:
            # Default heuristic: ~35% of weights offloaded to host RAM if total exceeds VRAM
            excess = max(0, (weights_mib + kv_mib + compute_overhead_mib) - int(target_vram_mib * 0.92))
            offloaded_ram = min(int(weights_mib * 0.75), max(excess, int(weights_mib * 0.25)))
        est_vram = max(1024, weights_mib - offloaded_ram) + kv_mib + compute_overhead_mib
        est_ram = offloaded_ram + 1024
    else:
        # tiered_ssd_offload (Strata family): active hot window in VRAM + RAM cache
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
    min_ctx: int = 2048,
    max_ctx_cap: int = 262144,
) -> int:
    """Analytically seed maximum `n_ctx` that fits inside `target_vram_mib` for `parallel` slots."""
    kvq = kv_quant or KvQuant()
    weights_mib = max(1, int(round(artifact.size_bytes / MIB)))
    compute_overhead_mib = max(512, min(2048, int(round(weights_mib * 0.05)) + 384))

    if offload_strategy == "moe_ram_offload":
        offloaded = int(moe_ram_mib) if moe_ram_mib else int(weights_mib * 0.35)
        resident_weights_mib = max(1024, weights_mib - min(weights_mib, offloaded))
    elif offload_strategy == "tiered_ssd_offload":
        resident_weights_mib = min(weights_mib, max(2048, int(target_vram_mib * 0.55)))
    else:
        resident_weights_mib = weights_mib

    available_kv_mib = target_vram_mib - resident_weights_mib - compute_overhead_mib
    if available_kv_mib <= 0:
        return min_ctx

    bpt = kv_bytes_per_token(artifact, kvq) * max(1, int(parallel))
    raw_tokens = int((available_kv_mib * MIB) / max(1.0, bpt))
    cap = min(max_ctx_cap, artifact.n_ctx_train or max_ctx_cap)
    # Round down to a clean 1024-token boundary
    bounded = max(min_ctx, min(cap, (raw_tokens // 1024) * 1024))
    return bounded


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
