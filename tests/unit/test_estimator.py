"""Unit tests for analytical VRAM/RAM/n_ctx estimator, clamped capacity math, and max-context probes."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.bench.estimator import (
    compute_calibrated_capacity_mib,
    estimate_max_n_ctx,
    estimate_memory_footprint,
)
from chassis.bench.probes import ProbeStepMeasurement, run_max_context_probe
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    ModelArtifact,
    RunConfig,
)
from chassis.core.workspace import Workspace


def _sample_artifact() -> ModelArtifact:
    return ModelArtifact(
        artifact_id="sha256:qwen4",
        name="Qwen4-35B-A3B",
        path="/models/qwen4.gguf",
        format="gguf",
        size_bytes=16 * 1024 * 1024 * 1024,  # 16 GiB
        sha256="a" * 64,
        arch="qwen3moe",
        n_layer=48,
        n_head_kv=4,
        head_dim=128,
        n_ctx_train=131072,
        n_expert=128,
        n_expert_used=8,
    )


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 3090",
                gpu_uuid="GPU-0000",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


def test_analytical_estimator_parallel_and_kv_quant_scaling() -> None:
    art = _sample_artifact()

    est_q8_p1 = estimate_memory_footprint(
        artifact=art, n_ctx=32768, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0"), target_vram_mib=23552
    )
    est_q8_p4 = estimate_memory_footprint(
        artifact=art, n_ctx=32768, parallel=4, kv_quant=KvQuant(k="q8_0", v="q8_0"), target_vram_mib=23552
    )
    est_sjkvarn = estimate_memory_footprint(
        artifact=art, n_ctx=32768, parallel=1, kv_quant=KvQuant(k="sjkvarn3", v="sjkvarn2"), target_vram_mib=23552
    )

    assert est_q8_p4.kv_cache_mib == pytest.approx(est_q8_p1.kv_cache_mib * 4, rel=0.02)
    assert est_sjkvarn.kv_cache_mib < est_q8_p1.kv_cache_mib

    max_ctx_q8 = estimate_max_n_ctx(artifact=art, target_vram_mib=23552, kv_quant=KvQuant(k="q8_0", v="q8_0"))
    max_ctx_f16 = estimate_max_n_ctx(artifact=art, target_vram_mib=23552, kv_quant=KvQuant(k="f16", v="f16"))
    assert max_ctx_q8 > max_ctx_f16


def test_exact_clamped_capacity_formula_and_tight_headroom_warning() -> None:
    # Normal margin: 20480 * 1.12 = 22938 <= 24320
    normal = compute_calibrated_capacity_mib(20480, 24320, margin_pct=12)
    assert normal.calibrated_mib == 22938
    assert normal.tight_headroom_warning is False

    # Small peak uses floor margin of 512 MiB: 2000 * 0.12 = 240 < 512 -> 2000 + 512 = 2512
    floor_margin = compute_calibrated_capacity_mib(2000, 24320, margin_pct=12)
    assert floor_margin.calibrated_mib == 2512
    assert floor_margin.tight_headroom_warning is False

    # Tight headroom (< 512 MiB left): clamps to ceiling AND sets warning
    tight = compute_calibrated_capacity_mib(23200, 23552, margin_pct=12)
    assert tight.calibrated_mib == 23552
    assert tight.headroom_mib == 352
    assert tight.tight_headroom_warning is True


@pytest.mark.asyncio
async def test_max_context_probe_wddm_spillover_and_capacity_writeback(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = _hw()
    art = _sample_artifact()

    slot = RunConfig(
        config_id="qwen-probe",
        status="uncalibrated",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:llamAmpere",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000")],
            offload_strategy="vram_only",
            calibration_margin_pct=12,
        ),
        runtime=ConfigRuntime(n_ctx=8192, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
    )
    store.save_config(slot)

    seed = estimate_max_n_ctx(artifact=art, target_vram_mib=23552, kv_quant=slot.runtime.kv_quant)

    async def _fake_eval(n_ctx: int) -> ProbeStepMeasurement:
        # Simulate WDDM silent host-RAM spillover once n_ctx >= seed
        if n_ctx >= seed:
            return ProbeStepMeasurement(
                n_ctx=n_ctx,
                succeeded=True,
                decode_tps=48.0,
                peak_vram_by_pool={"gpu0": 23100},
                startup_host_rss_mib=1000,
                post_prefill_host_rss_mib=3200,  # 2200 MiB delta > 1024 tolerance -> WDDM spillover!
            )
        return ProbeStepMeasurement(
            n_ctx=n_ctx,
            succeeded=True,
            decode_tps=65.0,
            peak_vram_by_pool={"gpu0": 20480},
            startup_host_rss_mib=1000,
            post_prefill_host_rss_mib=1200,
        )

    res = await run_max_context_probe(
        config=slot,
        artifact=art,
        hw=hw,
        evaluator=_fake_eval,
        config_store=store,
        kv_spill_tolerance_mib=1024,
    )
    assert res.stop_reason == "wddm_rss_spillover"
    assert res.best_n_ctx < seed
    assert res.observed_peak_mib == {"gpu0": 20480}
    assert res.calibrated_capacities_mib == {"gpu0": 22938}

    reloaded = store.load_config("qwen-probe")
    assert reloaded is not None
    assert reloaded.status == "ready"
    assert reloaded.placement.calibrated_capacities_mib == {"gpu0": 22938}
