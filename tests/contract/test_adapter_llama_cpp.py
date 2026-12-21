"""Contract tests for GGUF header parsing and Tier-1 llama.cpp family engine adapters."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    LoadedLora,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
)
from chassis.engines.base import EngineAdapter
from chassis.engines.llama_cpp import LlamaCppAdapter, LlamaCppCustomAdapter, LlamAmpereAdapter
from chassis.engines.registry import build_default_registry
from chassis.library.artifacts import inspect_gguf_artifact, parse_gguf_header
from tests.fakes.gguf_builder import write_synthetic_gguf


def _hw(gpus: list[GpuInfo], *, p2p_ready: bool = False) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        cuda_version="13.0",
        gpus=gpus,
        p2p_ready=p2p_ready,
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=61440, ram_available_mib=50000
        ),
    )


def _gpu(idx: int, sm_major: int, sm_minor: int, pci: str, uuid: str) -> GpuInfo:
    return GpuInfo(
        index=idx,
        pool=f"gpu{idx}",
        name=f"RTX Test {idx}",
        gpu_uuid=uuid,
        pci_bus_id=pci,
        sm_major=sm_major,
        sm_minor=sm_minor,
        sm_arch=f"sm_{sm_major}{sm_minor}",
        vram_total_mib=24576,
        vram_usable_mib=23552,
    )


def test_gguf_header_parser_extracts_arch_kv_and_moe_fields(tmp_path: Path) -> None:
    gguf_path = write_synthetic_gguf(
        tmp_path / "qwen4-35b-a3b-Q4_K_M.gguf",
        {
            "general.architecture": "qwen3moe",
            "general.name": "Qwen4-35B-A3B",
            "general.file_type": 15,  # Q4_K_M
            "qwen3moe.block_count": 48,
            "qwen3moe.attention.head_count": 32,
            "qwen3moe.attention.head_count_kv": 4,
            "qwen3moe.attention.key_length": 128,
            "qwen3moe.attention.value_length": 128,
            "qwen3moe.context_length": 131072,
            "qwen3moe.expert_count": 128,
            "qwen3moe.expert_used_count": 8,
            "tokenizer.chat_template": "{{ messages }}",
        },
    )

    header = parse_gguf_header(gguf_path)
    assert header.version == 3
    assert header.arch == "qwen3moe"
    assert header.quant == "Q4_K_M"
    assert header.n_layer == 48
    assert header.n_head_kv == 4
    assert header.head_dim == 128
    assert header.n_ctx_train == 131072
    assert header.n_expert == 128
    assert header.n_expert_used == 8
    assert header.has_chat_template is True

    artifact = inspect_gguf_artifact(gguf_path, compute_sha256=True)
    assert artifact.artifact_id.startswith("sha256:")
    assert artifact.format == "gguf"
    assert artifact.n_layer == 48
    assert artifact.n_head_kv == 4
    assert artifact.head_dim == 128


@pytest.mark.parametrize(
    "adapter_cls",
    [LlamaCppAdapter, LlamAmpereAdapter, LlamaCppCustomAdapter],
)
@pytest.mark.asyncio
async def test_llama_cpp_adapters_satisfy_contract(
    tmp_path: Path,
    adapter_cls: type[LlamaCppAdapter],
) -> None:
    adapter = adapter_cls()
    assert isinstance(adapter, EngineAdapter)
    assert "openai" in adapter.protocols
    assert "anthropic" in adapter.protocols
    assert adapter.lora_capability == "per_request"
    assert adapter.check_endpoint == "/health"

    gguf = write_synthetic_gguf(
        tmp_path / "model.gguf",
        {"general.architecture": "llama", "llama.block_count": 32, "llama.attention.head_count_kv": 8},
    )
    artifact = inspect_gguf_artifact(gguf)
    tpl = tmp_path / "fixed.jinja"
    tpl.write_text("{{ messages }}", encoding="utf-8")
    lora0 = tmp_path / "coding.gguf"
    lora0.write_bytes(b"GGUF")

    fake_bin = tmp_path / "fake-llama-server"
    fake_bin.write_text(
        "#!/bin/sh\necho '--port --ctx-size --parallel --jinja --lora-init-without-apply'\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    hw_ampere = _hw(
        [
            _gpu(0, 8, 6, "0000:09:00.0", "GPU-0000"),
            _gpu(1, 8, 6, "0000:0a:00.0", "GPU-1111"),
        ],
        p2p_ready=False,
    )
    slot = SlotConfig(
        slot_id="test-slot",
        artifact_id=artifact.artifact_id,
        engine_component=adapter.component_id,
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000"),
                SlotGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-1111"),
            ]
        ),
        runtime=SlotRuntime(
            n_ctx=32768,
            parallel=2,
            kv_quant=KvQuant(k="q8_0", v="q8_0"),
            loaded_loras=[LoadedLora(id=0, lora_id="coding", default_scale=0.0)],
            extra_args=["--flash-attn", "on"],
        ),
    )

    spec = adapter.build_launch_spec(
        slot=slot,
        artifact=artifact,
        binary_path=fake_bin,
        port=18080,
        hw=hw_ampere,
        synth_dir=tmp_path / "synth",
        template_path=tpl,
        lora_paths={0: lora0},
    )

    assert "--port" in spec.argv and "18080" in spec.argv
    assert "--parallel" in spec.argv and "2" in spec.argv
    assert "--jinja" in spec.argv
    assert "--chat-template-file" in spec.argv and str(tpl.resolve()) in spec.argv
    assert "--lora-init-without-apply" in spec.argv
    assert "--lora" in spec.argv and str(lora0.resolve()) in spec.argv
    assert str(tpl.resolve()) in spec.ro_bind_paths
    assert str(lora0.resolve()) in spec.ro_bind_paths
    # Multi-GPU without P2P must inject P2P auto-gating env fallbacks
    assert spec.env_overrides.get("NCCL_P2P_DISABLE") == "1"
    assert spec.env_overrides.get("GGML_CUDA_DISABLE_P2P") == "1"

    doc = await adapter.doctor(fake_bin, hw_ampere)
    assert doc.healthy is True

    timings = adapter.extract_engine_timings(
        {"timings": {"prompt_per_second": 1200.5, "predicted_per_second": 84.2, "prompt_ms": 21.0}}
    )
    assert timings is not None
    assert timings.prefill_tps == pytest.approx(1200.5)
    assert timings.decode_tps == pytest.approx(84.2)
    assert timings.prompt_eval_ms == pytest.approx(21.0)


def test_llamampere_hardware_predicate_and_specific_flags(tmp_path: Path) -> None:
    registry = build_default_registry()
    hw_ampere = _hw([_gpu(0, 8, 6, "0000:09:00.0", "GPU-3090")], p2p_ready=False)
    hw_blackwell = _hw([_gpu(0, 12, 0, "0000:01:00.0", "GPU-5090")], p2p_ready=False)

    ampere_matches = {f"{a.family}:{a.variant}" for a in registry.matching_hardware(hw_ampere)}
    blackwell_matches = {f"{a.family}:{a.variant}" for a in registry.matching_hardware(hw_blackwell)}

    assert "llama.cpp:llamAmpere" in ampere_matches
    assert "llama.cpp:llamAmpere" not in blackwell_matches
    assert "llama.cpp:baseline" in blackwell_matches

    adapter = registry.get("llama.cpp:llamAmpere")
    gguf = write_synthetic_gguf(tmp_path / "qwen.gguf", {"general.architecture": "qwen2"})
    artifact = inspect_gguf_artifact(gguf)

    slot = SlotConfig(
        slot_id="qwen-ampere",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:llamAmpere",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090")],
            offload_strategy="moe_ram_offload",
        ),
        runtime=SlotRuntime(
            n_ctx=65536,
            parallel=1,
            kv_quant=KvQuant(k="sjkvarn3", v="sjkvarn2"),
            engine_config_overrides={
                "preset": ["24dense", "headless"],
                "moe_ram_mib": 16384,
                "spec_type": "draft-mtp",
                "spec_draft_n_max": 4,
            },
        ),
    )

    spec = adapter.build_launch_spec(
        slot=slot,
        artifact=artifact,
        binary_path=tmp_path / "llama-server",
        port=18081,
        hw=hw_ampere,
        synth_dir=tmp_path / "synth",
        template_path=None,
        lora_paths={},
    )
    assert "--preset" in spec.argv and "24dense" in spec.argv and "headless" in spec.argv
    assert "--moe-ram-mib" in spec.argv and "16384" in spec.argv
    assert "--sjkvarn-body-type" in spec.argv and "auto" in spec.argv
    assert "--spec-type" in spec.argv and "draft-mtp" in spec.argv
    # Aggressive KV cache sjkvarn2 must be surfaced in active quality_shortcuts
    assert "kv_quant:sjkvarn3/sjkvarn2" in adapter.active_quality_shortcuts(slot)
