"""Unified parameterized contract test suite run against EVERY v1.0 EngineAdapter."""

from __future__ import annotations

import json
import stat
import tomllib
from pathlib import Path

import pytest
import yaml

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
from chassis.engines.base import EngineAdapter
from chassis.engines.provisioner import EngineProvisioner
from chassis.engines.registry import build_registry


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
    "llama.cpp:glimmer-turbo",
    "llama.cpp:custom",
    "strata:baseline",
    "strata:PolyStrata",
    "strata:pancake-strata",
    "strata:UnbiasedStrata",
    "strata:basalt",
    "strata:basalt-ampere",
    "ninfer:official",
    "ninfer:community",
    "exllamav3:tabbyapi",
]


@pytest.mark.parametrize("component_id", ALL_COMPONENT_IDS)
@pytest.mark.asyncio
async def test_all_engine_adapters_unified_contract(tmp_path: Path, component_id: str) -> None:
    registry = build_registry()
    adapter = registry.get(component_id)
    assert isinstance(adapter, EngineAdapter)
    assert adapter.family in {"llama.cpp", "strata", "ninfer", "exllamav3"}
    assert "openai" in adapter.protocols
    assert adapter.check_endpoint.startswith("/")

    hw = _hw_dual_ampere_blackwell()
    assert adapter.matches_hardware(hw) is True

    # Create fake executable supporting both `--help` and `doctor`
    if getattr(adapter, "manifest", None) is not None and adapter.manifest.launch.runtime == "python_script":
        venv_root = tmp_path / f"venv_{component_id.replace(':', '_')}"
        fake_bin = venv_root / "bin" / "python"
        fake_bin.parent.mkdir(parents=True, exist_ok=True)
        script_rel = adapter.manifest.launch.script_relpath or "src/main.py"
        script_file = venv_root / script_rel
        script_file.parent.mkdir(parents=True, exist_ok=True)
        script_file.write_text("print('ok')\n", encoding="utf-8")
    else:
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
    slot = RunConfig(
        config_id="contract-slot",
        artifact_id=artifact.artifact_id,
        engine_component=component_id,
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090"),
                ConfigGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-5090"),
            ]
        ),
        runtime=ConfigRuntime(
            n_ctx=32768,
            parallel=2,
            kv_quant=KvQuant(k="int8", v="int8"),
            engine_config_overrides={"tail_skip": True, "thinking_loop_guard": True, "speculative_backend": "mtp"},
        ),
    )

    synth_dir = tmp_path / "synth"
    spec = adapter.build_launch_spec(
        config=slot,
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
    registry = build_registry()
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
    plan = EngineProvisioner(ws, ConfigStore(ws), registry).build_uv_venv_plan("exllamav3:tabbyapi")
    assert plan["env"]["UV_PYTHON_INSTALL_DIR"] == str(ws.python_dir)
    assert plan["env"]["UV_CACHE_DIR"] == str(ws.uv_cache_dir)
    assert str(ws.venvs_dir) in plan["venv_dir"]


@pytest.mark.asyncio
async def test_basalt_ampere_predicate_and_strict_v010_schema(tmp_path: Path) -> None:
    from chassis.bench.estimator import kv_bits_for_quant
    from chassis.core.models import SamplerSettings

    registry = build_registry()
    basalt_bw = registry.get("strata:basalt")
    basalt_amp = registry.get("strata:basalt-ampere")

    assert registry.get_repo("strata:basalt-ampere") == "dunkman/Basalt-Ampere"
    assert set(basalt_bw.protocols) == {"openai", "anthropic"}
    assert set(basalt_amp.protocols) == {"openai", "anthropic"}
    assert kv_bits_for_quant("nvfp4") == 4.5
    assert kv_bits_for_quant("k8v4") == 6.2
    assert kv_bits_for_quant("k8v5") == 6.8

    hw_sm86 = HardwareProfile(
        os_name="Linux",
        driver_version="580.65.06",
        cuda_version="13.0",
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
            )
        ],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )
    hw_sm80 = hw_sm86.model_copy(
        update={
            "gpus": [
                hw_sm86.gpus[0].model_copy(
                    update={"name": "NVIDIA A100-PCIE-40GB", "sm_major": 8, "sm_minor": 0, "sm_arch": "sm_80"}
                )
            ]
        }
    )
    hw_sm120 = hw_sm86.model_copy(
        update={
            "gpus": [
                hw_sm86.gpus[0].model_copy(
                    update={"name": "NVIDIA GeForce RTX 5090", "sm_major": 12, "sm_minor": 0, "sm_arch": "sm_120"}
                )
            ]
        }
    )

    assert basalt_amp.matches_hardware(hw_sm86) is True
    assert basalt_amp.matches_hardware(hw_sm80) is True
    assert basalt_amp.matches_hardware(hw_sm120) is False
    assert basalt_bw.matches_hardware(hw_sm86) is False
    assert basalt_bw.matches_hardware(hw_sm120) is True

    pack = tmp_path / "Qwen4-35B-A3B-UD-IQ3_XXS.basalt"
    pack.write_bytes(b"BASALT")
    artifact = ModelArtifact(
        artifact_id="sha256:basaltpack",
        name="Qwen4-35B-A3B-UD-IQ3_XXS",
        path=str(pack),
        format="basalt",
        quant="UD-IQ3_XXS",
        size_bytes=2048,
        sha256="b" * 64,
    )
    slot = RunConfig(
        config_id="qwen4-basalt-ampere",
        artifact_id=artifact.artifact_id,
        engine_component="strata:basalt-ampere",
        reasoning_mode="high",
        sampler=SamplerSettings(temperature=0.6, top_p=0.95, repeat_penalty=1.05),
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090")],
            offload_strategy="moe_ram_offload",
        ),
        runtime=ConfigRuntime(
            n_ctx=65536,
            parallel=4,
            kv_quant=KvQuant(k="k8v4", v="k8v4"),
            engine_config_overrides={
                "drafter": "dflash2",
                "spec": 8,
                "vision": "dynamic",
                "relaxed_drafting": 0.5,
                "thinking_loop_tokens": 2048,
                "resident_budget_gib": 16,
            },
        ),
    )

    spec = basalt_amp.build_launch_spec(
        config=slot,
        artifact=artifact,
        binary_path=tmp_path / "basalt",
        port=18090,
        hw=hw_sm86,
        synth_dir=tmp_path / "synth",
        template_path=None,
        lora_paths={},
    )
    cfg = json.loads(spec.synthesized_files["engine_config.json"])
    assert cfg["version"] == 2
    assert cfg["server"] == {"host": "127.0.0.1", "port": 18090}
    m0 = cfg["models"][0]
    assert m0["kv"] == "k8v4"
    assert m0["max-context"] == 65536
    assert m0["max-running"] == 4
    assert m0["drafter"] == "dflash2"
    assert m0["spec"] == 8
    assert m0["vision"] == "dynamic"
    assert m0["temperature"] == 0.6
    assert m0["top-p"] == 0.95
    assert m0["repetition-penalty"] == 1.05
    assert m0["reasoning-effort"] == "high"
    assert m0["relaxed-drafting"] == 0.5
    assert m0["thinking-loop-tokens"] == 2048
    # Forbidden non-schema keys must not be emitted
    for forbidden in ("parallel", "sampling", "reasoning", "thinking-loop-guard", "chat-template-file", "mmproj", "lora"):
        assert forbidden not in m0
    assert cfg["engine"]["resident-experts"] is True
    assert cfg["engine"]["resident-budget-gib"] == 16
    assert "offload-strategy" not in cfg["engine"]

    # Verify Blackwell strata:basalt enforces the exact same strict v0.10.0 schema & forbidden keys
    bw_spec = basalt_bw.build_launch_spec(
        config=slot.model_copy(update={"engine_component": "strata:basalt"}),
        artifact=artifact,
        binary_path=tmp_path / "basalt",
        port=18091,
        hw=hw_sm120,
        synth_dir=tmp_path / "synth_bw",
        template_path=None,
        lora_paths={},
    )
    bw_cfg = json.loads(bw_spec.synthesized_files["engine_config.json"])
    bw_m0 = bw_cfg["models"][0]
    assert bw_m0["temperature"] == 0.6
    assert bw_m0["reasoning-effort"] == "high"
    for forbidden in ("parallel", "sampling", "reasoning", "thinking-loop-guard", "chat-template-file", "mmproj", "lora"):
        assert forbidden not in bw_m0
    assert "offload-strategy" not in bw_cfg["engine"]
    assert "quant:nvfp4" in basalt_bw.active_quality_shortcuts(slot)

    shortcuts = basalt_amp.active_quality_shortcuts(slot)
    assert "kv_quant:k8v4" in shortcuts
    assert "relaxed_drafting" in shortcuts
    assert "thinking_loop_guard" in shortcuts
    assert "quant:nvfp4" not in shortcuts


def test_basalt_and_basalt_ampere_manifest_contract() -> None:
    registry = build_registry()
    basalt = registry.get_manifest("strata:basalt")
    ampere = registry.get_manifest("strata:basalt-ampere")
    assert basalt.hardware.sm_in == [(12, 0)]
    assert basalt.runtime_prereqs.cuda_min == (13, 0)
    assert "cublas_13" in basalt.runtime_prereqs.required_libs
    assert basalt.memory.kv_default == "int8"
    assert ampere.extends == "strata:basalt"
    assert ampere.hardware.sm_in == [(8, 0), (8, 6)]
    assert ampere.runtime_prereqs.cuda_min == (12, 0)
    assert ampere.runtime_prereqs.required_libs == ["cublas_12"]
    assert "cublas_13" not in ampere.runtime_prereqs.required_libs
    assert ampere.launch.config_file is not None and ampere.launch.config_file.format == "json"
    # extends inheritance: serving/launch/memory inherited from basalt
    assert ampere.serving.protocols == basalt.serving.protocols
    assert ampere.memory.kv_default == basalt.memory.kv_default
    rule_ids = [r.id for r in basalt.quality_shortcut_rules]
    assert "tail_skip" in rule_ids and "thinking_loop_guard" in rule_ids
    assert "nvfp4_intrinsic" not in [r.id for r in ampere.quality_shortcut_rules]


def test_dynamic_kv_allocation_manifests() -> None:
    registry = build_registry()
    assert registry.get_manifest("exllamav3:tabbyapi").dynamic_kv_allocation is True
    assert registry.get_manifest("vllm:baseline").dynamic_kv_allocation is True
    assert registry.get_manifest("llama.cpp:baseline").dynamic_kv_allocation is False
    assert registry.get("exllamav3:tabbyapi").dynamic_kv_allocation is True
    assert registry.get("vllm:baseline").dynamic_kv_allocation is True


def test_all_builtin_manifests_validate_against_json_schema(tmp_path: Path) -> None:
    import jsonschema

    from chassis.engines.manifest import load_builtin_raw_manifests, resolve_engine_manifests

    schema = json.loads(Path("docs/engine_manifest.schema.json").read_text(encoding="utf-8"))
    _, builtin = load_builtin_raw_manifests()
    assert builtin, "expected built-in manifests"
    # Raw YAML (pre-extends) must validate: drop `extends` children are still valid
    # EngineManifest instances (post-resolution) must validate strictly.
    resolved, _ = resolve_engine_manifests(builtin, {})
    for _mid, manifest in resolved.items():
        jsonschema.validate(manifest.model_dump(mode="json"), schema)
    # The exported schema file must match a fresh export.
    from chassis.engines.manifest import export_engine_manifest_json_schema

    assert schema == export_engine_manifest_json_schema()
