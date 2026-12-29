"""Unit tests for canonical Pydantic v2 models, PCI normalization, and ConfigStore configs/roles."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ApiRole,
    KvQuant,
    LoadedLora,
    PluginManifest,
    RolesConfig,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    ConfigScheduling,
    SettingsConfig,
    normalize_pci_bus_id,
)
from chassis.core.workspace import Workspace


def test_normalize_pci_bus_id_variants() -> None:
    assert normalize_pci_bus_id("00000000:0A:00.0") == "0000:0a:00.0"
    assert normalize_pci_bus_id(b"0000:01:00.0\x00".rstrip(b"\x00")) == "0000:01:00.0"
    assert normalize_pci_bus_id("0a:00.0") == "0000:0a:00.0"
    assert normalize_pci_bus_id("0000:0B:00.1") == "0000:0b:00.1"


def test_canonical_config_yaml_roundtrip(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    config = RunConfig(
        config_id="qwen4-35b-a3b-gpu1",
        status="ready",
        artifact_id="sha256:9f86d081884c7d65",
        engine_component="llama.cpp:llamAmpere",
        protocols=["openai", "anthropic"],
        tags=["coding-candidate", "dflash"],
        expose_in_api=False,
        scheduling=ConfigScheduling(evict_cost=10, ttl_seconds=900, preload=False),
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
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
        runtime=ConfigRuntime(
            n_ctx=65536,
            parallel=1,
            kv_quant=KvQuant(k="q8_0", v="q8_0"),
            chat_template_id="froggeric-qwen-v22.5",
            loaded_loras=[LoadedLora(id=0, lora_id="qwen-coding-harness-v2", default_scale=0.0)],
            extra_args=["--flash-attn", "on"],
        ),
    )

    assert config.placement.gpus[0].pci_bus_id == "0000:0a:00.0"
    assert config.tags == ["coding-candidate", "dflash"]
    assert config.expose_in_api is False

    store.save_config(config)
    loaded = store.load_config("qwen4-35b-a3b-gpu1")
    assert loaded == config
    assert len(store.list_configs()) == 1


def test_run_config_defaults_and_tag_normalization() -> None:
    config = RunConfig(config_id="plain", artifact_id="sha256:1", engine_component="llama.cpp:baseline")
    assert config.schema_version == 2
    assert config.expose_in_api is False
    assert config.tags == []
    assert config.status == "uncalibrated"
    dup = RunConfig(config_id="dup", artifact_id="sha256:1", engine_component="llama.cpp:baseline", tags=[" a ", "a", "", "b"])
    assert dup.tags == ["a", "b"]


def test_flat_roles_roundtrip_and_helpers(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    roles = RolesConfig(
        roles=[
            ApiRole(id="coding", label="Coding", color="#60a5fa", desc="Code", config_id="qwen4-35b-a3b-gpu1"),
            ApiRole(id="chatting", label="Chatting", color="#38bdf8", desc="Chat", config_id=None),
            ApiRole(id="review", label="Review", config_id="qwen4-35b-a3b-gpu1"),
        ]
    )
    assert roles.schema_version == 2
    assert roles.get("coding").config_id == "qwen4-35b-a3b-gpu1"
    assert [r.id for r in roles.roles_for_config("qwen4-35b-a3b-gpu1")] == ["coding", "review"]
    assert roles.pinned_map() == {"coding": "qwen4-35b-a3b-gpu1", "review": "qwen4-35b-a3b-gpu1"}
    assert roles.unpin_config("qwen4-35b-a3b-gpu1") == ["coding", "review"]
    assert roles.pinned_map() == {}
    store.save_roles(roles)
    assert store.load_roles() == roles


def test_roles_default_and_duplicate_ids() -> None:
    default = RolesConfig()
    assert {r.id for r in default.roles} == {"chatting", "coding"}
    assert all(r.config_id is None for r in default.roles)
    with pytest.raises(Exception, match="Duplicate role IDs"):
        RolesConfig(roles=[ApiRole(id="x", label="X"), ApiRole(id="x", label="X2")])


def test_settings_ignores_legacy_role_definitions() -> None:
    parsed = SettingsConfig.model_validate({"role_definitions": [{"id": "coder", "label": "Coder"}], "daemon_port": 9000})
    assert parsed.daemon_port == 9000
    assert not hasattr(parsed, "role_definitions")


def test_plugin_manifest_validation(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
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
            "permissions": ["configs:read", "leases:write", "provenance:read"],
        }
    )
    assert manifest.id == "chariot"
    assert manifest.ui.mount_mode == "proxy_first_party"
