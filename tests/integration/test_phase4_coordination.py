"""Phase 4.1 integration tests: hot-reload settings, rig-mode power profiles, persisted plugin tokens, and benchmark binary validation."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    PluginManifest,
    PluginRuntimeConfig,
    PluginUiConfig,
    PowerProfile,
    RigMode,
    RolesConfig,
    SettingsConfig,
    SlotConfig,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.ecosystem.plugins import PluginManager, build_comfyui_router_model_config
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def test_plugin_tokens_persist_across_restarts_and_comfyui_evict_cost(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    tokens1: dict[str, set[str]] = {}
    pm1 = PluginManager(ws, tokens1)
    manifest = PluginManifest(
        id="persist-test",
        name="Persist Test",
        version="1.0.0",
        ui=PluginUiConfig(tab_label="Persist", route="/plugins/persist-test/"),
        runtime=PluginRuntimeConfig(upstream_url="http://127.0.0.1:9199"),
        permissions=["slots:read"],
    )
    loaded1 = pm1.register_manifest(manifest, persist=True)
    tok_file = ws.config_dir / "plugin_tokens.json"
    assert tok_file.is_file()
    if os.name == "posix":
        assert (tok_file.stat().st_mode & 0o777) == 0o600

    # New PluginManager (simulating daemon restart) MUST preserve the same issued token
    tokens2: dict[str, set[str]] = {}
    pm2 = PluginManager(ws, tokens2)
    reloaded = pm2.load_all()
    assert len(reloaded) == 1
    assert reloaded[0].token == loaded1.token
    assert tokens2[loaded1.token] == {"slots:read"}

    # ComfyUI router config emits snake_case `evict_cost`
    cfg = build_comfyui_router_model_config(comfyui_cmd="python main.py --port ${PORT}", evict_cost=7)
    assert cfg["evict_cost"] == 7
    assert "evictCost" not in cfg


def test_settings_hot_reload_rig_mode_power_profile_and_missing_bench_binary(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_settings(
        SettingsConfig(
            power_profiles=[
                PowerProfile(id="eco", label="Eco", limits_w={"0000:09:00.0": 220}),
                PowerProfile(id="max", label="Max", limits_w={"0000:09:00.0": 350}),
            ]
        )
    )
    store.save_roles(
        RolesConfig(
            active_mode="daily",
            modes={
                "daily": RigMode(label="Daily", power_profile="max"),
                "quiet": RigMode(label="Quiet", power_profile="eco"),
            },
        )
    )

    gguf = write_synthetic_gguf(ws.models_dir / "demo.gguf", {"general.architecture": "llama"})
    assert gguf.is_file()

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # 1. PUT /api/v1/settings hot-reloads egress_watchdog & telemetry settings
        cur = client.get("/api/v1/settings").json()
        cur["egress_allowlist"] = ["huggingface.co", "custom.example.org"]
        cur["temp_warn_c"] = 70
        r_set = client.put("/api/v1/settings", json=cur)
        assert r_set.status_code == 200
        assert "custom.example.org" in app.state.chassis.egress_watchdog.allowlist
        assert app.state.chassis.telemetry.settings.temp_warn_c == 70

        # 2. Activating Rig Mode applies its configured power_profile
        r_mode = client.post("/api/v1/modes/quiet/activate")
        assert r_mode.status_code == 200
        assert r_mode.json()["power_profile_applied"] == "eco"
        assert store.load_settings().active_power_profile == "eco"

        # 3. POST /api/v1/benchmarks/runs rejects missing engine binary with 409 (no orphan DB row!)
        scanned = client.post("/api/v1/artifacts/scan").json()["artifacts"]
        assert len(scanned) == 1
        slot = SlotConfig(
            slot_id="no-bin-slot",
            artifact_id=scanned[0]["artifact_id"],
            engine_component="llama.cpp:baseline",
        )
        assert client.post("/api/v1/slots", json=slot.model_dump(mode="json")).status_code == 201
        r_bench = client.post(
            "/api/v1/benchmarks/runs",
            json={"slot_id": "no-bin-slot", "mode": "target_ctx", "profile_name": "quick"},
        )
        assert r_bench.status_code == 409
        assert client.get("/api/v1/benchmarks/runs").json() == []
