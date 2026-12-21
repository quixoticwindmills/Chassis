"""Unit tests for canonical Pydantic v2 models, PCI normalization, and ConfigStore slots/roles."""

from __future__ import annotations

from pathlib import Path

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    KvQuant,
    LoadedLora,
    PluginManifest,
    RigMode,
    RolesConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
    SlotScheduling,
    VirtualAlias,
    normalize_pci_bus_id,
)
from chassis.core.workspace import Workspace


def test_normalize_pci_bus_id_variants() -> None:
    assert normalize_pci_bus_id("00000000:0A:00.0") == "0000:0a:00.0"
    assert normalize_pci_bus_id(b"0000:01:00.0\x00".rstrip(b"\x00")) == "0000:01:00.0"
    assert normalize_pci_bus_id("0a:00.0") == "0000:0a:00.0"
    assert normalize_pci_bus_id("0000:0B:00.1") == "0000:0b:00.1"


def test_canonical_slot_yaml_roundtrip(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    slot = SlotConfig(
        slot_id="qwen4-35b-a3b-gpu1",
        status="ready",
        artifact_id="sha256:9f86d081884c7d65",
        engine_component="llama.cpp:llamAmpere",
        protocols=["openai", "anthropic"],
        scheduling=SlotScheduling(evict_cost=10, ttl_seconds=900, preload=False),
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu1",
                    pci_bus_id="00000000:0A:00.0",
                    gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                )
            ],
            offload_strategy="moe_ram_offload",
            calibration_margin_pct=12,
            observed_peak_mib={"gpu1": 20480, "ram": 9120},
            calibrated_capacities_mib={"gpu1": 22938, "ram": 10214},
        ),
        runtime=SlotRuntime(
            n_ctx=65536,
            parallel=1,
            kv_quant=KvQuant(k="q8_0", v="q8_0"),
            chat_template_id="froggeric-qwen-v22.5",
            loaded_loras=[LoadedLora(id=0, lora_id="qwen-coding-harness-v2", default_scale=0.0)],
            extra_args=["--flash-attn", "on"],
        ),
        virtual_aliases=[
            VirtualAlias(
                alias_id="qwen4-35b:thinking",
                strip_params=["top_p"],
                set_params={"chat_template_kwargs": {"enable_thinking": True}},
            ),
            VirtualAlias(alias_id="qwen4-35b:plain"),
        ],
    )

    assert slot.placement.gpus[0].pci_bus_id == "0000:0a:00.0"
    assert slot.virtual_aliases[0].is_parameterized is True
    assert slot.virtual_aliases[1].is_parameterized is False

    store.save_slot(slot)
    loaded = store.load_slot("qwen4-35b-a3b-gpu1")
    assert loaded == slot
    assert len(store.list_slots()) == 1


def test_roles_and_plugin_manifest_validation(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    roles = RolesConfig(
        active_mode="daily_driver",
        modes={
            "daily_driver": RigMode(
                label="Daily Driver",
                power_profile="balanced",
                roles={"default": "qwen4-35b:thinking", "coder": "qwen4-35b:coding"},
            ),
            "eval_mode": RigMode(
                label="Eval Mode",
                power_profile="locked_eval",
                disable_ttl_eviction=True,
                roles={"default": "qwen4-35b:thinking"},
            ),
        },
    )
    store.save_roles(roles)
    assert store.load_roles() == roles

    manifest = PluginManifest.model_validate(
        {
            "schema_version": 1,
            "id": "chariot",
            "name": "Chariot",
            "version": "1.0.0",
            "chassis_api_range": ">=1.0.0 <2.0.0",
            "ui": {
                "tab_label": "Chariot",
                "icon": "trophy",
                "route": "/plugins/chariot/",
                "mount_mode": "proxy_first_party",
            },
            "runtime": {"upstream_url": "http://127.0.0.1:8431", "managed_cmd": None},
            "permissions": ["slots:read", "leases:write", "provenance:read"],
        }
    )
    assert manifest.id == "chariot"
    assert manifest.ui.mount_mode == "proxy_first_party"
