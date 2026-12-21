"""Integration tests for Milestone 9 Web SPA serving, Settings, Model Families, Power Profiles, and Engine metadata."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.models import (
    PowerProfile,
    RoleDefinition,
    SamplerSettings,
    SettingsConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def test_spa_static_serving_and_m9_system_apis(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    write_synthetic_gguf(ws.models_dir / "Qwen3-27B-Q6_K.gguf", {"general.architecture": "qwen3"})

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # 1. Built React 19 SPA & PWA manifest are served by FastAPI
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "Chassis" in index_resp.text
        assert '<div id="root"></div>' in index_resp.text

        manifest_resp = client.get("/manifest.webmanifest")
        assert manifest_resp.status_code == 200
        assert manifest_resp.json()["short_name"] == "Chassis"

        # SPA client-side route fallback works, while unknown /api/* stays 404
        spa_route = client.get("/models/qwen3-27b")
        assert spa_route.status_code == 200
        assert '<div id="root"></div>' in spa_route.text
        assert client.get("/api/v1/does-not-exist").status_code == 404

        # 2. Settings GET/PUT round-trips Roles, Thermal Thresholds, and Power Profiles
        s_resp = client.get("/api/v1/settings")
        assert s_resp.status_code == 200
        s_data = SettingsConfig.model_validate(s_resp.json())
        assert len(s_data.role_definitions) >= 4
        s_data.ui_theme = "catppuccin"
        s_data.temp_warn_c = 68
        s_data.temp_crit_c = 82
        s_data.power_enabled = True
        s_data.power_profiles = [
            PowerProfile(id="quiet", label="Quiet", limits_w={"0000:09:00.0": 240}),
            PowerProfile(id="max", label="Max Perf", limits_w={"0000:09:00.0": 350}),
        ]
        s_data.role_definitions.append(
            RoleDefinition(id="research", label="Research", color="#38bdf8", api_exposed=False)
        )
        put_s = client.put("/api/v1/settings", json=s_data.model_dump(mode="json"))
        assert put_s.status_code == 200
        assert put_s.json()["ui_theme"] == "catppuccin"
        assert put_s.json()["temp_warn_c"] == 68

        # 3. Power profile activation persists active_power_profile
        p_resp = client.post("/api/v1/power/profiles/quiet/activate")
        assert p_resp.status_code == 200
        assert p_resp.json()["active_power_profile"] == "quiet"

        # 4. Artifacts scan + auto-inferred ModelFamily + explicit family assignment
        scan_resp = client.post("/api/v1/artifacts/scan")
        assert scan_resp.status_code == 200
        assert scan_resp.json()["count"] == 1
        art_id = scan_resp.json()["artifacts"][0]["artifact_id"]

        fams_resp = client.get("/api/v1/families")
        assert fams_resp.status_code == 200
        fams = fams_resp.json()["families"]
        assert len(fams) == 1
        assert fams[0]["variants"][0]["artifact_id"] == art_id

        assign_resp = client.post(
            "/api/v1/families/qwen3-27b/assign",
            json={
                "artifact_id": art_id,
                "family_name": "Qwen3 27B",
                "hf_repo": "Qwen/Qwen3-27B",
            },
        )
        assert assign_resp.status_code == 200
        assert assign_resp.json()["families"][0]["hf_repo"] == "Qwen/Qwen3-27B"
        assert ws.model_families_json.exists()

        # 5. Slot CRUD preserves new UI run/sampler fields
        hw = client.get("/api/v1/hardware").json()
        gpu0 = hw["gpus"][0]
        slot = SlotConfig(
            slot_id="qwen3-27b-coding",
            display_name="Qwen3 27B · Coding",
            starred=True,
            role_id="coding",
            reasoning_mode="high",
            sampler=SamplerSettings(temperature=0.2, top_p=0.95, top_k=40, min_p=0.05),
            artifact_id=art_id,
            engine_component="llama.cpp:baseline",
            placement=SlotPlacement(
                gpus=[
                    SlotGpuBinding(
                        pool=gpu0["pool"],
                        pci_bus_id=gpu0["pci_bus_id"],
                        gpu_uuid=gpu0["gpu_uuid"],
                    )
                ]
            ),
        )
        c_slot = client.post("/api/v1/slots", json=slot.model_dump(mode="json"))
        assert c_slot.status_code == 201
        assert c_slot.json()["sampler"]["temperature"] == 0.2
        assert c_slot.json()["reasoning_mode"] == "high"
        assert c_slot.json()["starred"] is True

        # 6. Updates metadata includes GitHub URLs + router logs stream responds cleanly
        u_resp = client.get("/api/v1/updates")
        assert u_resp.status_code == 200
        assert "github.com/mostlygeek/llama-swap" in u_resp.json()["router_meta"]["github_url"]
        assert any("github.com" in (a.get("github_url") or "") for a in u_resp.json()["adapters"])

        logs_resp = client.get("/api/v1/router/logs/stream")
        assert logs_resp.status_code == 200

        status_resp = client.get("/api/v1/system/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["active_power_profile"] == "quiet"
