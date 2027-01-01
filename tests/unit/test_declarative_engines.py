"""Comprehensive tests for declarative engine manifests, inheritance, vLLM, compatibility, and confinement."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chassis.core.models import (
    ComponentLock,
    ComponentVersion,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    LoadedLora,
    ModelArtifact,
    RolesConfig,
    RunConfig,
    SamplerSettings,
    SettingsConfig,
    UpstreamLock,
)
from chassis.core.workspace import Workspace, WorkspaceError
from chassis.daemon.app import create_app
from chassis.engines.declarative import (
    DeclarativeEngineAdapter,
    evaluate_compatibility,
    validate_manifest_expressions,
)
from chassis.engines.manifest import ManifestLoadError, export_engine_manifest_json_schema
from chassis.engines.registry import build_registry
from chassis.router.compiler import compile_llama_swap_config


def _make_heterogeneous_hw(*, cuda_version: str = "12.6", os_name: str = "Linux") -> HardwareProfile:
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
                vram_usable_mib=22528,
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
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def test_all_builtin_manifests_pass_static_expression_validation() -> None:
    reg = build_registry()
    assert len(reg.list_manifests()) >= 13
    assert reg.get_component("llama-swap").provisioning.repo == "mostlygeek/llama-swap"
    for manifest in reg.list_manifests():
        errs = validate_manifest_expressions(manifest)
        assert errs == [], f"Expression validation errors in {manifest.id}: {errs}"

    schema = export_engine_manifest_json_schema()
    assert "properties" in schema and "launch" in schema["properties"]


def test_vllm_baseline_launch_spec_and_router_lora_and_sampler_compilation(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = build_registry(ws)
    adapter = reg.get("vllm:baseline")
    assert isinstance(adapter, DeclarativeEngineAdapter)
    assert adapter.startup_timeout_s == 120
    assert adapter.sandbox_shm_mib == 4096
    assert adapter.sandbox_env.get("HF_HUB_OFFLINE") == "1"
    assert adapter.lora_routing_mode == "model_name"

    hw = _make_heterogeneous_hw(cuda_version="12.6")
    model_dir = tmp_path / "Qwen3-32B-AWQ"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"quantization_config": {"quant_method": "awq"}}', encoding="utf-8")

    artifact = ModelArtifact(
        artifact_id="sha256:vllmtest",
        name="Qwen3-32B-AWQ",
        path=str(model_dir),
        format="safetensors",
        quant_scheme="AWQ",
        size_bytes=16 * 1024**3,
        sha256="a" * 64,
    )
    lora_dir = tmp_path / "coding-peft"
    lora_dir.mkdir()

    slot = RunConfig(
        config_id="qwen3-vllm",
        artifact_id=artifact.artifact_id,
        engine_component="vllm:baseline",
        sampler=SamplerSettings(temperature=0.6, top_p=0.95),
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090"),
                ConfigGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-5090"),
            ]
        ),
        runtime=ConfigRuntime(
            n_ctx=32768,
            parallel=8,
            kv_quant=KvQuant(k="q8_0", v="q8_0"),  # Must alias safely to "auto" on vLLM!
            loaded_loras=[LoadedLora(id=0, lora_id="coding-lora", default_scale=1.0)],
        ),
    )

    venv_py = ws.venvs_dir / "vllm_baseline" / "v1" / "bin" / "python"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("#!/bin/sh\n", encoding="utf-8")

    spec = adapter.build_launch_spec(
        config=slot,
        artifact=artifact,
        binary_path=venv_py,
        port=18090,
        hw=hw,
        synth_dir=tmp_path / "synth",
        template_path=None,
        lora_paths={0: lora_dir},
    )
    assert spec.argv[:3] == [str(venv_py), "-m", "vllm.entrypoints.openai.api_server"]
    assert "--kv-cache-dtype" in spec.argv
    assert spec.argv[spec.argv.index("--kv-cache-dtype") + 1] == "auto"
    assert "--tensor-parallel-size" in spec.argv
    assert spec.argv[spec.argv.index("--tensor-parallel-size") + 1] == "2"
    assert "--gpu-memory-utilization" in spec.argv
    assert "--enable-lora" in spec.argv
    assert "--lora-modules" in spec.argv
    assert f"coding-lora={lora_dir.resolve()}" in spec.argv
    assert spec.env_overrides.get("VLLM_NO_USAGE_STATS") == "1"
    assert spec.env_overrides.get("NCCL_P2P_DISABLE") == "1"
    assert str(ws.venvs_dir / "vllm_baseline" / "v1") in spec.ro_bind_paths

    # Router compilation forwards vLLM sampler defaults; model_name LoRA routing uses the config ID
    compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=[slot], roles=RolesConfig(), registry=reg)
    entry = compiled.config["models"]["qwen3-vllm"]
    assert entry["useModelName"] == "qwen3-vllm"
    assert entry["filters"]["setParams"]["temperature"] == 0.6
    # Exclusive GPU pool default claims full usable pool ceiling per bound GPU
    caps = compiled.config["models"]["qwen3-vllm"]["capacities"]
    assert caps["gpu0"] == hw.gpus[0].vram_usable_mib
    assert caps["gpu1"] == hw.gpus[1].vram_usable_mib


def test_engines_d_extends_cycle_detection_and_duplicate_id_guard(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    # 1. Valid fork via extends + $append + keyed-list merge
    (ws.engines_dir / "ik_llama.yaml").write_text(
        """
schema_version: 1
id: "llama.cpp:ik_llama"
extends: "llama.cpp:baseline"
priority: 70
display_name: "ik_llama.cpp"
accepts:
  - format: "gguf"
    quants_deny: []
launch:
  base_args:
    $append: ["-fa", "on"]
""",
        encoding="utf-8",
    )
    reg = build_registry(ws)
    ik = reg.get_manifest("llama.cpp:ik_llama")
    assert ik.family == "llama.cpp" and ik.variant == "ik_llama"
    assert "-fa" in ik.launch.base_args and "--jinja" in ik.launch.base_args
    assert ik.accepts[0].quants_deny == []
    assert len(reg.get_sources("llama.cpp:ik_llama")) == 2

    # 2. In-place hot reload preserves object identity
    reg_id = id(reg)
    (ws.engines_dir / "ik_llama.yaml").unlink()
    reg.reload()
    assert id(reg) == reg_id
    assert "llama.cpp:ik_llama" not in {m.id for m in reg.list_manifests()}

    # 3. Duplicate ID guard
    (ws.engines_dir / "a.yaml").write_text('id: "custom:dup"\n', encoding="utf-8")
    (ws.engines_dir / "b.yaml").write_text('id: "custom:dup"\n', encoding="utf-8")
    with pytest.raises(ManifestLoadError, match="Duplicate engine id"):
        build_registry(ws)
    (ws.engines_dir / "a.yaml").unlink()
    (ws.engines_dir / "b.yaml").unlink()

    # 4. Cycle detection
    (ws.engines_dir / "c1.yaml").write_text('id: "cyc:one"\nextends: "cyc:two"\n', encoding="utf-8")
    (ws.engines_dir / "c2.yaml").write_text('id: "cyc:two"\nextends: "cyc:one"\n', encoding="utf-8")
    with pytest.raises(ManifestLoadError, match="Circular engine manifest inheritance"):
        build_registry(ws)


def test_sandboxed_expression_validator_rejects_unsafe_roots_and_filters() -> None:
    reg = build_registry()
    base = reg.get_manifest("strata:baseline").model_copy(deep=True)
    assert base.launch.config_file is not None
    base.launch.config_file.template["bad_root"] = "{{ __import__('os').system('id') }}"
    base.launch.config_file.template["bad_filter"] = "{{ port | nonexistent_filter }}"
    errs = validate_manifest_expressions(base)
    assert any("disallowed context root" in e for e in errs)
    assert any("disallowed filter" in e for e in errs)


def test_per_gpu_compatibility_missing_prereqs_and_priority_ranking() -> None:
    reg = build_registry()
    hw = _make_heterogeneous_hw(cuda_version="12.6")

    # 1. FP8 safetensors on vLLM: gpu0 (sm_86) incompatible, gpu1 (sm_120) compatible!
    fp8_art = ModelArtifact(
        artifact_id="sha256:fp8art",
        name="Qwen3-32B-FP8",
        path="/models/qwen3-fp8",
        format="safetensors",
        quant_scheme="FP8",
        size_bytes=32 * 1024**3,
        sha256="b" * 64,
    )
    vllm_res = evaluate_compatibility(reg.get_manifest("vllm:baseline"), fp8_art, hw)
    assert vllm_res.status == "compatible"
    assert vllm_res.per_pool["gpu0"].status == "incompatible"
    assert vllm_res.per_pool["gpu1"].status == "compatible"

    # 2. Basalt on RTX 5090 with CUDA 12.6 -> matches_hardware True, compatibility missing_prereqs
    basalt_art = ModelArtifact(
        artifact_id="sha256:basaltart",
        name="Qwen-NVFP4.basalt",
        path="/models/qwen.basalt",
        format="basalt",
        size_bytes=16 * 1024**3,
        sha256="c" * 64,
    )
    basalt_manifest = reg.get_manifest("strata:basalt")
    assert reg.get("strata:basalt").matches_hardware(hw) is True
    basalt_res = evaluate_compatibility(basalt_manifest, basalt_art, hw)
    assert basalt_res.status == "missing_prereqs"
    assert basalt_res.prereq_warnings
    assert basalt_res.per_pool["gpu0"].status == "incompatible"
    assert basalt_res.per_pool["gpu1"].status == "missing_prereqs"

    # 3. Priority ranking: llamAmpere outranks llama.cpp:baseline on sm_86
    gguf_art = ModelArtifact(
        artifact_id="sha256:ggufart",
        name="Qwen3-32B-Q4_K_M.gguf",
        path="/models/qwen.gguf",
        format="gguf",
        quant_scheme="Q4_K_M",
        size_bytes=18 * 1024**3,
        sha256="d" * 64,
    )
    r_base = evaluate_compatibility(reg.get_manifest("llama.cpp:baseline"), gguf_art, hw, target_gpus=[hw.gpus[0]])
    r_amp = evaluate_compatibility(reg.get_manifest("llama.cpp:llamAmpere"), gguf_art, hw, target_gpus=[hw.gpus[0]])
    assert r_amp.status == "optimal"
    assert r_amp.rank_score > r_base.rank_score


def test_symlink_preserving_venv_confinement_and_per_slot_compiler_resilience(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    # Create a fake confined Python under data/python and symlink data/venvs/vllm/v1/bin/python -> it
    py_target = ws.python_dir / "cpython-3.12" / "bin" / "python3"
    py_target.parent.mkdir(parents=True, exist_ok=True)
    py_target.write_text("#!/bin/sh\n", encoding="utf-8")

    venv_py = ws.venvs_dir / "vllm_baseline" / "v1" / "bin" / "python"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(py_target, venv_py)

    lock = UpstreamLock(
        components={
            "vllm:baseline": ComponentLock(
                active_version="v1",
                versions={
                    "v1": ComponentVersion(
                        platform="linux-amd64",
                        asset="vllm-v1",
                        url="pypi://vllm",
                        sha256="0" * 64,
                        install_dir="data/venvs/vllm_baseline/v1",
                        binary_relpath="bin/python",
                    )
                },
            ),
            "bad:escape": ComponentLock(
                active_version="v1",
                versions={
                    "v1": ComponentVersion(
                        platform="linux-amd64",
                        asset="bad",
                        url="local",
                        sha256="0" * 64,
                        install_dir="data/venvs/../../etc",
                        binary_relpath="passwd",
                    )
                },
            ),
        }
    )
    resolved = ws.resolve_component_binary(lock, "vllm:baseline")
    # Must preserve the venv symlink path (not dereference into data/python/) so pyvenv.cfg activates!
    assert resolved == venv_py
    assert str(ws.venvs_dir) in str(resolved)

    with pytest.raises(WorkspaceError):
        ws.resolve_component_binary(lock, "bad:escape")

    # Per-slot compiler resilience: missing custom engine skips only that slot with a warning
    hw = _make_heterogeneous_hw()
    healthy_slot = RunConfig(
        config_id="healthy",
        artifact_id="sha256:a",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090")]
        ),
    )
    broken_slot = RunConfig(
        config_id="broken",
        artifact_id="sha256:b",
        engine_component="custom:deleted_engine",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-3090")]
        ),
    )
    compiled = compile_llama_swap_config(
        workspace=ws, hw=hw, configs=[healthy_slot, broken_slot], roles=RolesConfig()
    )
    assert "healthy" in compiled.config["models"]
    assert "broken" not in compiled.config["models"]
    assert any("custom:deleted_engine" in w for w in compiled.warnings)


def _build_llama_launch_spec(
    registry,
    tmp_path: Path,
    engine_id: str,
    runtime: ConfigRuntime,
):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    companion = tmp_path / "vector.gguf"
    companion.write_bytes(b"vector")
    artifact = ModelArtifact(
        artifact_id="sha256:abliteration",
        name="model",
        path=str(model),
        format="gguf",
        size_bytes=7,
    )
    config = RunConfig(
        config_id="abliteration",
        artifact_id=artifact.artifact_id,
        engine_component=engine_id,
        runtime=runtime,
    )
    return registry.get(engine_id).build_launch_spec(
        config=config,
        artifact=artifact,
        binary_path=tmp_path / "llama-server",
        port=18080,
        hw=_make_heterogeneous_hw(),
        synth_dir=tmp_path / "synth",
        template_path=None,
        lora_paths={},
    ), companion


def test_abliteration_defaults_and_llamampere_decensor_rendering(tmp_path: Path) -> None:
    defaults = ConfigRuntime()
    assert defaults.enable_abliteration is False
    assert defaults.abliteration_path is None
    assert defaults.abliteration_mode == "auto"
    assert defaults.abliteration_scale is None
    legacy = RunConfig.model_validate(
        {
            "schema_version": 2,
            "config_id": "legacy",
            "artifact_id": "sha256:legacy",
            "engine_component": "llama.cpp:baseline",
            "runtime": {"n_ctx": 4096},
        }
    )
    assert legacy.runtime.enable_abliteration is False

    registry = build_registry()
    manifest = registry.get_manifest("llama.cpp:llamAmpere")
    assert {"mmproj", "drafter", "lora", "template", "control_vector", "decensor"} <= set(
        manifest.accepts[0].companions
    )
    companion = tmp_path / "vector.gguf"
    spec, companion = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:llamAmpere",
        ConfigRuntime(
            enable_abliteration=True,
            abliteration_path=str(companion),
            abliteration_scale=0.75,
        ),
    )
    assert spec.argv[spec.argv.index("--decensor") + 1] == str(companion)
    assert spec.argv[spec.argv.index("--decensor-strength") + 1] == "0.75"
    assert spec.argv.count("--decensor") == 1
    assert "--control-vector" not in spec.argv
    assert "--control-vector-scaled" not in spec.argv

    automatic, _ = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:llamAmpere",
        ConfigRuntime(enable_abliteration=True),
    )
    assert automatic.argv[automatic.argv.index("--decensor") + 1] == "auto"

    disabled, _ = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:llamAmpere",
        ConfigRuntime(abliteration_path="auto", abliteration_scale=1.0),
    )
    assert "--decensor" not in disabled.argv
    assert "--decensor-strength" not in disabled.argv
    assert "--control-vector" not in disabled.argv
    assert "--control-vector-scaled" not in disabled.argv


def test_abliteration_override_precedence_and_baseline_control_vector_rendering(tmp_path: Path) -> None:
    registry = build_registry()
    companion = tmp_path / "vector.gguf"
    spec, companion = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:baseline",
        ConfigRuntime(
            enable_abliteration=True,
            abliteration_mode="control_vector",
            abliteration_path=str(companion),
            abliteration_scale=1.25,
        ),
    )
    assert spec.argv[spec.argv.index("--control-vector-scaled") + 1] == f"{companion}:1.25"
    assert "--control-vector" not in spec.argv
    assert "--decensor" not in spec.argv

    unscaled, _ = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:baseline",
        ConfigRuntime(
            enable_abliteration=True,
            abliteration_path=str(companion),
            extra_args=["--control-vector", "custom.gguf"],
        ),
    )
    assert unscaled.argv.count(str(companion)) == 0
    assert unscaled.argv.count("custom.gguf") == 1

    overridden, _ = _build_llama_launch_spec(
        registry,
        tmp_path,
        "llama.cpp:llamAmpere",
        ConfigRuntime(
            enable_abliteration=True,
            abliteration_scale=0.5,
            engine_config_overrides={"decensor_strength": 2.0, "cvec_mode": "auto"},
        ),
    )
    assert overridden.argv[overridden.argv.index("--decensor-strength") + 1] == "2.0"
    assert "0.5" not in overridden.argv
    assert overridden.argv[overridden.argv.index("--cvec-mode") + 1] == "auto"


def test_live_egress_allowlist_reload_and_hook_toggle_blocked_over_http(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    app = create_app(
        workspace=ws,
        router_base_url="http://127.0.0.1:1",
        start_telemetry=False,
        start_router_sse=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        state = app.state.chassis
        assert "pypi.org" not in state.egress_watchdog.allowlist

        settings = SettingsConfig(
            egress_allowlist=["huggingface.co", "pypi.org"],
            allow_engine_python_hooks=True,  # Must be ignored over HTTP!
        )
        resp = client.put(
            "/api/v1/settings",
            json=settings.model_dump(mode="json"),
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["allow_engine_python_hooks"] is False
        assert "pypi.org" in state.egress_watchdog.allowlist


def test_mixed_gpu_target_gpus_does_not_poison_compatible_gpu() -> None:
    reg = build_registry()
    hw = HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        cuda_version="13.0",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 2080 Ti",
                gpu_uuid="GPU-2080",
                pci_bus_id="0000:08:00.0",
                sm_major=7,
                sm_minor=5,
                sm_arch="sm_75",
                vram_total_mib=11264,
                vram_usable_mib=10240,
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-3090",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=22528,
            ),
        ],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )
    gguf_art = ModelArtifact(
        artifact_id="sha256:gguf",
        name="Model.gguf",
        path="/models/model.gguf",
        format="gguf",
        quant_scheme="Q4_K_M",
        size_bytes=8 * 1024**3,
        sha256="a" * 64,
    )
    res_amp = evaluate_compatibility(
        reg.get_manifest("llama.cpp:llamAmpere"), gguf_art, hw, target_gpus=hw.gpus
    )
    assert res_amp.status == "optimal"
    assert res_amp.per_pool["gpu0"].status == "incompatible"
    assert res_amp.per_pool["gpu1"].status == "optimal"

    basalt_art = ModelArtifact(
        artifact_id="sha256:basalt",
        name="Model.basalt",
        path="/models/model.basalt",
        format="basalt",
        size_bytes=8 * 1024**3,
        sha256="b" * 64,
    )
    res_basalt = evaluate_compatibility(
        reg.get_manifest("strata:basalt-ampere"), basalt_art, hw, target_gpus=hw.gpus
    )
    assert res_basalt.status == "optimal"
    assert res_basalt.per_pool["gpu0"].status == "incompatible"
    assert res_basalt.per_pool["gpu1"].status == "optimal"


@pytest.mark.asyncio
async def test_doctor_fails_when_required_help_flag_missing(tmp_path: Path, monkeypatch) -> None:
    reg = build_registry()
    manifest = reg.get_manifest("llama.cpp:baseline").model_copy(deep=True)
    manifest.diagnostics.required_help_flags = ["--model", "--port"]
    adapter = DeclarativeEngineAdapter(manifest)
    bin_path = tmp_path / "llama-server"
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    bin_path.chmod(0o755)
    hw = _make_heterogeneous_hw(cuda_version="12.6")

    # Help output has unrelated flags (--help, --version) but lacks --model and --port
    monkeypatch.setattr(adapter, "list_supported_flags", lambda _p: {"--help", "--version"})
    result = await adapter.doctor(bin_path, hw)
    assert result.healthy is False
    probe_check = next(c for c in result.checks if c.name == "cli_help_probe")
    assert probe_check.passed is False
    assert "--model" in probe_check.message


def test_serialize_toml_escapes_control_chars_and_nested_tables() -> None:
    import tomllib

    from chassis.engines.declarative import _serialize_toml

    raw = {
        "title": 'line1\nline2\t"quoted"\\slash\rcr',
        "server": {
            "host": "127.0.0.1",
            "limits": {
                "max_tokens": 4096,
                "enabled": True,
            },
        },
    }
    toml_text = _serialize_toml(raw)
    assert "[server.limits]" in toml_text
    parsed = tomllib.loads(toml_text)
    assert parsed == raw


def test_python_script_missing_entrypoint_raises_file_not_found(tmp_path: Path) -> None:
    reg = build_registry()
    adapter = reg.get("exllamav3:tabbyapi")
    fake_py = tmp_path / "venv" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        adapter._runtime_prefix(fake_py)


def test_builtin_manifest_fixes() -> None:
    reg = build_registry()
    tabby = reg.get_manifest("exllamav3:tabbyapi")
    assert "start.sh" not in tabby.provisioning.binary_names
    assert "main.py" not in tabby.provisioning.binary_names
    assert "lora.default_scale" in str(tabby.launch.config_file.template["model"]["loras"])
    assert all(k == k.lower() for k in tabby.memory.kv_bits_per_element)

    for fork_id in (
        "llama.cpp:custom",
        "strata:PolyStrata",
        "strata:pancake-strata",
        "strata:UnbiasedStrata",
        "ninfer:community",
    ):
        m = reg.get_manifest(fork_id)
        assert m.provisioning.repo is None, f"{fork_id} should not inherit upstream repo"
        assert m.provisioning.strategies == [], f"{fork_id} should have empty strategies"

    basalt_amp = reg.get_manifest("strata:basalt-ampere")
    for strat in basalt_amp.provisioning.strategies:
        assert strat.cuda_arch_override is None


def test_abliteration_path_bound_in_ro_binds(tmp_path: Path) -> None:
    registry = build_registry()
    companion = tmp_path / "vector.gguf"
    companion.write_bytes(b"vector")
    spec, companion = _build_llama_launch_spec(
        registry, tmp_path, "llama.cpp:baseline",
        ConfigRuntime(enable_abliteration=True, abliteration_mode="control_vector",
                      abliteration_path=str(companion), abliteration_scale=1.0),
    )
    assert str(companion.resolve()) in spec.ro_bind_paths
    # "auto" and missing files are not bound
    auto_spec, _ = _build_llama_launch_spec(
        registry, tmp_path, "llama.cpp:baseline",
        ConfigRuntime(enable_abliteration=True, abliteration_path="auto"),
    )
    assert "auto" not in auto_spec.ro_bind_paths
    missing = tmp_path / "nope.gguf"
    miss_spec, _ = _build_llama_launch_spec(
        registry, tmp_path, "llama.cpp:baseline",
        ConfigRuntime(enable_abliteration=True, abliteration_path=str(missing)),
    )
    assert str(missing.resolve()) not in miss_spec.ro_bind_paths
