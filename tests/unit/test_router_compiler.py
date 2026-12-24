"""Unit tests for the llama-swap compiler rules, uniqueness checks, uncalibrated fallback, and -validate gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    RigMode,
    RolesConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
    SlotScheduling,
    VirtualAlias,
)
from chassis.core.workspace import Workspace
from chassis.router.compiler import (
    RouterCompileError,
    RouterValidationError,
    compile_llama_swap_config,
    stage_and_promote_router_config,
)
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml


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
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="RTX 3090",
                gpu_uuid="GPU-1111",
                pci_bus_id="0000:0a:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=24320,
            ),
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


def test_compiler_setparams_non_duplication_profiles_and_auth(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    ws.auth_yaml.write_text("roles: []\nkeys: []\n", encoding="utf-8")

    slot = SlotConfig(
        slot_id="qwen4-35b-gpu1",
        status="ready",
        artifact_id="sha256:abc",
        engine_component="llama.cpp:llamAmpere",
        scheduling=SlotScheduling(evict_cost=20, ttl_seconds=600, preload=True),
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-1111")],
            calibrated_capacities_mib={"gpu1": 22000, "ram": 8000},
        ),
        runtime=SlotRuntime(strip_params=["frequency_penalty"]),
        virtual_aliases=[
            VirtualAlias(
                alias_id="qwen4-35b:coding",
                strip_params=["top_p"],
                set_params={"chat_template_kwargs": {"enable_thinking": True}},
            ),
            VirtualAlias(alias_id="qwen4-35b:plain"),
        ],
    )
    roles = RolesConfig(
        active_mode="daily_driver",
        modes={
            "daily_driver": RigMode(
                label="Daily Driver",
                roles={"coder": "qwen4-35b:coding", "default": "qwen4-35b:plain"},
            ),
            "eval_mode": RigMode(
                label="Eval Mode",
                disable_ttl_eviction=True,
                roles={"default": "qwen4-35b:coding"},
            ),
        },
    )

    compiled = compile_llama_swap_config(
        workspace=ws,
        hw=_hw(),
        slots=[slot],
        roles=roles,
        target_os="posix",
    )
    cfg = compiled.config
    assert cfg["includeAliasesInList"] is True
    assert cfg["routing"]["router"]["use"] == "capacity"
    assert cfg["routing"]["router"]["settings"]["capacity"] == {
        "pools": {
            "gpu0": 23552,
            "gpu1": 24320,
            "ram": 58000,
        }
    }
    assert cfg["auth"][0]["use"] == "authFile"
    assert cfg["auth"][0]["settings"]["path"] == str(ws.auth_yaml.resolve())
    assert cfg["hooks"]["on_startup"] == {"preload": ["qwen4-35b-gpu1"], "profile": "daily_driver"}
    assert cfg["profiles"]["daily_driver"]["pins"]["coder"] == "qwen4-35b:coding"

    m = cfg["models"]["qwen4-35b-gpu1"]
    assert m["evict_cost"] == 20
    assert m["aliases"] == ["qwen4-35b:plain"]
    # Parameterized VirtualAlias MUST NOT appear in aliases:
    assert "qwen4-35b:coding" not in m["aliases"]
    assert "qwen4-35b:coding" in m["filters"]["setParamsByID"]
    # Slot-wide stripParams MUST NOT silently hoist alias-level strip_params onto the base slot!
    assert m["filters"]["stripParams"] == "frequency_penalty"
    assert any("strip_params" in w for w in compiled.warnings)
    assert m["capacities"] == {"gpu1": 22000, "ram": 8000}
    assert m["unloadTimeout"] == 15
    assert "cmdStop" not in m

    # Windows compilation must emit cmdStop: chassis _worker-stop with --chassis-home
    compiled_win = compile_llama_swap_config(
        workspace=ws, hw=_hw(), slots=[slot], roles=roles, target_os="nt"
    )
    win_stop = compiled_win.config["models"]["qwen4-35b-gpu1"]["cmdStop"]
    assert "_worker-stop" in win_stop
    assert "--chassis-home" in win_stop

    # Eval Mode sets ttl: 0
    roles.active_mode = "eval_mode"
    compiled_eval = compile_llama_swap_config(workspace=ws, hw=_hw(), slots=[slot], roles=roles)
    assert compiled_eval.config["models"]["qwen4-35b-gpu1"]["ttl"] == 0


def test_compiler_uncalibrated_slot_never_emits_empty_capacities(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = SlotConfig(
        slot_id="uncal-slot",
        status="uncalibrated",
        artifact_id="sha256:xyz",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000")],
            calibrated_capacities_mib={},
        ),
    )

    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), slots=[slot], roles=RolesConfig())
    caps = compiled.config["models"]["uncal-slot"]["capacities"]
    assert caps == {"gpu0": 23552}
    assert compiled.warnings

    # With analytical fallback estimate, clamps to pool ceiling
    compiled_est = compile_llama_swap_config(
        workspace=ws,
        hw=_hw(),
        slots=[slot],
        roles=RolesConfig(),
        fallback_estimates={"uncal-slot": {"gpu0": 18000, "ram": 4096}},
    )
    assert compiled_est.config["models"]["uncal-slot"]["capacities"] == {
        "gpu0": 18000,
        "ram": 4096,
    }


def test_compiler_enforces_global_identifier_uniqueness(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = SlotConfig(
        slot_id="coder",
        artifact_id="sha256:1",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000")]
        ),
    )
    roles = RolesConfig(
        active_mode="daily_driver",
        modes={"daily_driver": RigMode(label="Daily", roles={"coder": "coder"})},
    )
    with pytest.raises(RouterCompileError, match="Global identifier collision"):
        compile_llama_swap_config(workspace=ws, hw=_hw(), slots=[slot], roles=roles)


def test_validation_gate_rejects_bad_config_and_stages_when_busy(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = SlotConfig(
        slot_id="s1",
        status="ready",
        artifact_id="sha256:1",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid="GPU-0000")],
            calibrated_capacities_mib={"gpu0": 12000},
        ),
    )
    compiled = compile_llama_swap_config(workspace=ws, hw=_hw(), slots=[slot], roles=RolesConfig())

    # Failing validator must block promotion
    with pytest.raises(RouterValidationError, match="bad yaml"):
        stage_and_promote_router_config(
            workspace=ws,
            compiled=compiled,
            validator=lambda _p: (False, "bad yaml"),
        )
    assert not ws.llama_swap_yaml.exists()

    # Valid config while in_flight > 0 stays staged in llama-swap.pending.yaml
    staged = stage_and_promote_router_config(
        workspace=ws,
        compiled=compiled,
        validator=validate_llama_swap_yaml,
        in_flight_requests=2,
        force=False,
    )
    assert staged.status == "staged"
    assert ws.llama_swap_pending_yaml.exists()
    assert not ws.llama_swap_yaml.exists()

    # Valid config when idle promotes cleanly
    applied = stage_and_promote_router_config(
        workspace=ws,
        compiled=compiled,
        validator=validate_llama_swap_yaml,
        in_flight_requests=0,
    )
    assert applied.status == "applied"
    assert ws.llama_swap_yaml.exists()
    assert not ws.llama_swap_pending_yaml.exists()
