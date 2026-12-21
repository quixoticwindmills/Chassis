"""Unified parameterized contract test suite run against EVERY v1.0 EngineAdapter."""

from __future__ import annotations

import json
import stat
import tomllib
from pathlib import Path

import pytest
import yaml

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    ModelArtifact,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
)
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter
from chassis.engines.exllamav3 import ExLlamaV3Adapter
from chassis.engines.registry import build_default_registry


def _hw_dual_ampere_blackwell(*, cuda_version: str = "13.0", os_name: str = "Linux") -> HardwareProfile:
    return HardwareProfile(
        os_name=os_name,
        driver_version="575.51.02",
        cuda_version=cuda_version,
        p2p_ready=False,
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-3090",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="NVIDIA GeForce RTX 5090",
                gpu_uuid="GPU-5090",
                pci_bus_id="0000:0a:00.0",
                sm_major=12,
                sm_minor=0,
                sm_arch="sm_120",
                vram_total_mib=32768,
                vram_usable_mib=32512,
            ),
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


ALL_COMPONENT_IDS = [
    "llama.cpp:baseline",
    "llama.cpp:llamAmpere",
    "llama.cpp:custom",
    "strata:baseline",
    "strata:PolyStrata",
    "strata:pancake-strata",
    "strata:UnbiasedStrata",
    "strata:basalt",
    "ninfer:official",
    "ninfer:community",
    "exllamav3:tabbyapi",
]


@pytest.mark.parametrize("component_id", ALL_COMPONENT_IDS)
@pytest.mark.asyncio
async def test_all_engine_adapters_unified_contract(tmp_path: Path, component_id: str) -> None:
    registry = build_default_registry()
    adapter = registry.get(component_id)
    assert isinstance(adapter, EngineAdapter)
    assert adapter.family in {"llama.cpp", "strata", "ninfer", "exllamav3"}
    assert "openai" in adapter.protocols
    assert adapter.check_endpoint.startswith("/")

    hw = _hw_dual_ampere_blackwell()
    assert adapter.matches_hardware(hw) is True

    # Create fake executable supporting both `--help` and `doctor`
    fake_bin = tmp_path / f"bin_{component_id.replace(':', '_')}"
    fake_bin.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"doctor\" ]; then echo 'cuBLAS CUDA 13 OK'; exit 0; fi\n"
        "echo '--port --ctx-size --config --host --parallel --jinja'\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    model_file = tmp_path / "qwen4-35b.gguf"
    model_file.write_bytes(b"WEIGHTS")
    tpl_file = tmp_path / "chat.jinja"
    tpl_file.write_text("{{ messages }}", encoding="utf-8")

    artifact = ModelArtifact(
        artifact_id="sha256:testart",
        name="Qwen4-35B-A3B",
        path=str(model_file),
        format="gguf",
        size_bytes=1024,
        sha256="a" * 64,
    )
    slot = SlotConfig(
        slot_id="contract-slot",
        artifact_id=artifact.artifact_id,
        engine_component=component_id,
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090"),
                SlotGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-5090"),
            ]
        ),
        runtime=SlotRuntime(
            n_ctx=32768,
            parallel=2,
            kv_quant=KvQuant(k="int8", v="int8"),
            engine_config_overrides={"tail_skip": True, "thinking_loop_guard": True, "speculative_backend": "mtp"},
        ),
    )

    synth_dir = tmp_path / "synth"
    spec = adapter.build_launch_spec(
        slot=slot,
        artifact=artifact,
        binary_path=fake_bin,
        port=18080,
        hw=hw,
        synth_dir=synth_dir,
        template_path=tpl_file,
        lora_paths={},
    )
    assert spec.argv and spec.argv[0] == str(fake_bin)
    assert str(model_file.resolve()) in spec.ro_bind_paths
    assert str(tpl_file.resolve()) in spec.ro_bind_paths
    # Multi-GPU with p2p_ready=False must inject safe NCCL fallback
    assert spec.env_overrides.get("NCCL_P2P_DISABLE") == "1"

    # Validate synthesized config syntax for config-driven engines!
    if adapter.family == "strata":
        assert "engine_config.json" in spec.synthesized_files
        parsed_json = json.loads(spec.synthesized_files["engine_config.json"])
        assert parsed_json["server"]["port"] == 18080
        assert parsed_json["models"][0]["max-context"] == 32768
        assert "tail_skip" in adapter.active_quality_shortcuts(slot)
        assert "thinking_loop_guard" in adapter.active_quality_shortcuts(slot)
    elif adapter.family == "ninfer":
        assert "engine_config.toml" in spec.synthesized_files
        parsed_toml = tomllib.loads(spec.synthesized_files["engine_config.toml"])
        assert parsed_toml["server"]["port"] == 18080
        assert parsed_toml["engine"]["max_context"] == 32768
        assert parsed_toml["speculative"]["backend"] == "mtp"
    elif adapter.family == "exllamav3":
        assert "config.yml" in spec.synthesized_files
        parsed_yaml = yaml.safe_load(spec.synthesized_files["config.yml"])
        assert parsed_yaml["network"]["port"] == 18080
        assert adapter.upstream_model_name(slot, artifact) == "Qwen4-35B-A3B"

    doc = await adapter.doctor(fake_bin, hw)
    assert doc.healthy is True
    assert adapter.list_supported_flags(fake_bin)
    timings = adapter.extract_engine_timings(
        {"timings": {"prompt_per_second": 900.0, "predicted_per_second": 70.0, "prompt_ms": 15.0}}
    )
    assert timings is not None and timings.decode_tps == pytest.approx(70.0)


@pytest.mark.asyncio
async def test_basalt_cuda13_doctor_and_exllamav3_confined_uv_plan(tmp_path: Path) -> None:
    registry = build_default_registry()
    basalt = registry.get("strata:basalt")
    ninfer_official = registry.get("ninfer:official")

    hw_cuda12 = _hw_dual_ampere_blackwell(cuda_version="12.6", os_name="Windows")
    assert ninfer_official.matches_hardware(hw_cuda12) is False  # Official NInfer is Linux-only

    fake_basalt = tmp_path / "basalt"
    fake_basalt.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_basalt.chmod(fake_basalt.stat().st_mode | stat.S_IXUSR)

    doc_fail = await basalt.doctor(fake_basalt, hw_cuda12)
    assert doc_fail.healthy is False
    assert any(c.name == "cuda13_cublas" and not c.passed for c in doc_fail.checks)

    ws = Workspace(tmp_path / "ws")
    exl3 = ExLlamaV3Adapter()
    plan = exl3.build_uv_venv_plan(ws)
    assert plan["env"]["UV_PYTHON_INSTALL_DIR"] == str(ws.python_dir)
    assert plan["env"]["UV_CACHE_DIR"] == str(ws.uv_cache_dir)
    assert str(ws.venvs_dir) in plan["venv_dir"]
