"""Unit tests for the llama-swap compiler: pins, unlisted, uniqueness, fallback, -validate."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from chassis.core.models import (
    ApiRole,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    ConfigScheduling,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    RolesConfig,
    RunConfig,
)
from chassis.core.workspace import Workspace
from chassis.router.compiler import (
    RouterCompileError,
    RouterValidationError,
    compile_llama_swap_config,
    make_llama_swap_validator,
    stage_and_promote_router_config,
)
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        gpus=[
            GpuInfo(index=0, pool="gpu0", name="RTX 3090", gpu_uuid="GPU-0000", pci_bus_id="0000:09:00.0",
                    sm_major=8, sm_minor=6, sm_arch="sm_86", vram_total_mib=24576, vram_usable_mib=23552),
            GpuInfo(index=1, pool="gpu1", name="RTX 3090", gpu_uuid="GPU-1111", pci_bus_id="0000:0a:00.0",
                    sm_major=8, sm_minor=6, sm_arch="sm_86", vram_total_mib=24576, vram_usable_mib=24320),
        ],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def _config(config_id="qwen4-35b-gpu1", **kw) -> RunConfig:
    defaults = dict(
        status="ready", artifact_id="sha256:abc", engine_component="llama.cpp:llamAmpere",
        scheduling=ConfigScheduling(evict_cost=20, ttl_seconds=600, preload=True),
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-1111")],
            calibrated_capacities_mib={"gpu1": 22000, "ram": 8000},
        ),
        runtime=ConfigRuntime(strip_params=["frequency_penalty"]),
    )
    defaults.update(kw)
    return RunConfig(config_id=config_id, **defaults)


def _roles(**pins) -> RolesConfig:
    return RolesConfig(roles=[ApiRole(id=k, label=k.title(), config_id=v) for k, v in pins.items()])


def test_compiler_pins_unlisted_default_and_auth(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    ws.auth_yaml.write_text("roles: []\nkeys: []\n", encoding="utf-8")
    compiled = compile_llama_swap_config(
        workspace=ws, hw=_hw(), configs=[_config()], roles=_roles(coding="qwen4-35b-gpu1", chatting=None), target_os="posix")
    cfg = compiled.config
    assert cfg["includeAliasesInList"] is True
    assert cfg["routing"]["router"]["use"] == "capacity"
    assert cfg["routing"]["router"]["settings"]["capacity"] == {"pools": {"gpu0": 23552, "gpu1": 24320, "ram": 58000}}
    assert cfg["auth"][0]["use"] == "authFile"
    assert cfg["auth"][0]["settings"]["path"] == str(ws.auth_yaml.resolve())
    assert cfg["profiles"]["default"]["pins"] == {"coding": "qwen4-35b-gpu1"}
    assert cfg["hooks"]["on_startup"] == {"preload": ["qwen4-35b-gpu1"], "profile": "default"}
    m = cfg["models"]["qwen4-35b-gpu1"]
    assert m["unlisted"] is True  # default: expose_in_api=False
    assert m["evict_cost"] == 20
    assert m["filters"]["stripParams"] == "frequency_penalty"
    assert m["capacities"] == {"gpu1": 22000, "ram": 8000}
    assert m["unloadTimeout"] == 25
    assert "cmdStop" not in m
    assert "--config qwen4-35b-gpu1" in m["cmd"] or "--config" in m["cmd"]


def test_expose_in_api_omits_unlisted(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config(expose_in_api=True)], roles=RolesConfig())
    assert "unlisted" not in compiled.config["models"]["qwen4-35b-gpu1"]
    assert "profiles" not in compiled.config
    assert compiled.config["hooks"] == {"on_startup": {"preload": ["qwen4-35b-gpu1"]}}


def test_multiple_roles_same_config(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    compiled = compile_llama_swap_config(
        workspace=ws, hw=_hw(), configs=[_config()],
        roles=_roles(coding="qwen4-35b-gpu1", review="qwen4-35b-gpu1", chatting=None))
    assert compiled.config["profiles"]["default"]["pins"] == {"coding": "qwen4-35b-gpu1", "review": "qwen4-35b-gpu1"}
    assert list(compiled.config["models"]) == ["qwen4-35b-gpu1"]


def test_windows_cmd_stop(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config()], roles=RolesConfig(), target_os="nt")
    stop = compiled.config["models"]["qwen4-35b-gpu1"]["cmdStop"]
    assert "_worker-stop" in stop and "--chassis-home" in stop and "--config" in stop


def test_compiler_uncalibrated_never_emits_empty_capacities(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = RunConfig(config_id="uncal", status="uncalibrated", artifact_id="sha256:xyz",
                     engine_component="llama.cpp:baseline",
                     placement=ConfigPlacement(gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000")], calibrated_capacities_mib={}))
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[slot], roles=RolesConfig())
    assert compiled.config["models"]["uncal"]["capacities"] == {"gpu0": 23552}
    assert compiled.warnings
    est = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[slot], roles=RolesConfig(), fallback_estimates={"uncal": {"gpu0": 18000, "ram": 4096}})
    assert est.config["models"]["uncal"]["capacities"] == {"gpu0": 18000, "ram": 4096}


def test_global_uniqueness_config_vs_role(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    with pytest.raises(RouterCompileError, match="Global identifier collision"):
        compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config("coder")], roles=_roles(coder="coder"))


def test_dangling_role_target(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    with pytest.raises(RouterCompileError, match="Dangling role target"):
        compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config()], roles=_roles(coding="missing-config"))
    # Disabled config is not a valid target
    with pytest.raises(RouterCompileError, match="Dangling role target"):
        compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config(enabled=False)], roles=_roles(coding="qwen4-35b-gpu1"))


def test_validation_gate_and_staging(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config("s1")], roles=RolesConfig())
    with pytest.raises(RouterValidationError, match="bad yaml"):
        stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=lambda _p: (False, "bad yaml"))
    assert not ws.llama_swap_yaml.exists()
    staged = stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=validate_llama_swap_yaml, in_flight_requests=2)
    assert staged.status == "staged" and ws.llama_swap_pending_yaml.exists() and not ws.llama_swap_yaml.exists()
    applied = stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=validate_llama_swap_yaml, in_flight_requests=0)
    assert applied.status == "applied" and ws.llama_swap_yaml.exists() and not ws.llama_swap_pending_yaml.exists()


def test_real_llama_swap_validate_if_present(tmp_path: Path) -> None:
    binary = shutil.which("llama-swap")
    if not binary:
        pytest.skip("llama-swap binary not on PATH")
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), configs=[_config()], roles=_roles(coding="qwen4-35b-gpu1"))
    path = ws.llama_swap_yaml
    path.write_text(compiled.yaml_text, encoding="utf-8")
    ok, out = make_llama_swap_validator(Path(binary))(path)
    assert ok, out
    assert yaml.safe_load(compiled.yaml_text)["profiles"]["default"]["pins"] == {"coding": "qwen4-35b-gpu1"}
