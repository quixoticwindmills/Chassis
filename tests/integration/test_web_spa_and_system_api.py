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

        # 7. Family-level mmproj / vision / audio companion discovery, attach & detach
        mmproj_file = ws.models_dir / "mmproj-Qwen3-VL-BF16.gguf"
        write_synthetic_gguf(mmproj_file, {"general.architecture": "clip"})
        media_resp = client.get("/api/v1/artifacts/media")
        assert media_resp.status_code == 200
        assert any("mmproj" in m["name"].lower() for m in media_resp.json()["media"])

        attach_resp = client.post(
            "/api/v1/families/qwen3-27b/companions",
            json={"kind": "mmproj", "path": str(mmproj_file), "set_as_default_mmproj": True},
        )
        assert attach_resp.status_code == 201
        attached_id = attach_resp.json()["companion"]["asset_id"]
        qwen_fam = attach_resp.json()["families"][0]
        assert qwen_fam["has_vision"] is True
        assert qwen_fam["default_mmproj_path"] == str(mmproj_file.resolve())

        detach_resp = client.delete(f"/api/v1/families/qwen3-27b/companions/{attached_id}")
        assert detach_resp.status_code == 200
        assert detach_resp.json()["deleted"] is True


def test_adapters_wire_sampler_reasoning_mmproj_and_compiler_filters_non_api_roles(
    tmp_path: Path,
) -> None:
    import json

    import yaml

    from chassis.core.models import (
        GpuInfo,
        HardwareProfile,
        HostMemoryInfo,
        ModelArtifact,
        RigMode,
        RolesConfig,
        SlotRuntime,
    )
    from chassis.engines.registry import build_registry
    from chassis.router.compiler import compile_llama_swap_config

    registry = build_registry()

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    model_file = tmp_path / "qwen3.gguf"
    model_file.write_bytes(b"GGUF")
    mmproj_file = tmp_path / "mmproj-qwen3.gguf"
    mmproj_file.write_bytes(b"MMPROJ")
    bin_file = tmp_path / "engine-bin"
    bin_file.write_text("#!/bin/sh\n", encoding="utf-8")

    hw = HardwareProfile(
        os_name="Linux",
        driver_version="575.51",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 5090",
                gpu_uuid="GPU-aaa",
                pci_bus_id="0000:01:00.0",
                sm_major=12,
                sm_minor=0,
                sm_arch="sm_120",
                vram_total_mib=32768,
                vram_usable_mib=32000,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=60000, ram_available_mib=50000
        ),
    )
    artifact = ModelArtifact(
        artifact_id="sha256:1234",
        name="qwen3",
        path=str(model_file),
        format="gguf",
        size_bytes=1024,
        sha256="1234",
        mmproj_path=str(mmproj_file),
    )
    slot = SlotConfig(
        slot_id="qwen3-coding",
        status="ready",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        reasoning_mode="high",
        sampler=SamplerSettings(
            temperature=0.25,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            repeat_penalty=1.05,
            seed=42,
        ),
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-aaa")],
            calibrated_capacities_mib={"gpu0": 16000},
        ),
        runtime=SlotRuntime(n_ctx=32768, enable_vision=True),
    )

    # 1. llama.cpp emits sampler, reasoning effort, and --mmproj + ro_bind
    l_spec = registry.get("llama.cpp:baseline").build_launch_spec(
        slot, artifact, bin_file, 18080, hw, tmp_path / "s1", None, {}
    )
    assert "--temp" in l_spec.argv and "0.25" in l_spec.argv
    assert "--top-k" in l_spec.argv and "40" in l_spec.argv
    assert "--seed" in l_spec.argv and "42" in l_spec.argv
    assert "--reasoning" in l_spec.argv and "--reasoning-effort" in l_spec.argv and "high" in l_spec.argv
    assert "--mmproj" in l_spec.argv
    assert str(mmproj_file.resolve()) in l_spec.ro_bind_paths

    # Disabling vision omits --mmproj & omits mmproj from ro_bind_paths; reasoning=off emits --reasoning-budget 0
    slot_no_vis = slot.model_copy(
        update={
            "reasoning_mode": "off",
            "runtime": slot.runtime.model_copy(update={"enable_vision": False}),
        }
    )
    l_spec2 = registry.get("llama.cpp:baseline").build_launch_spec(
        slot_no_vis, artifact, bin_file, 18080, hw, tmp_path / "s2", None, {}
    )
    assert "--mmproj" not in l_spec2.argv
    assert str(mmproj_file.resolve()) not in l_spec2.ro_bind_paths
    assert "--reasoning-budget" in l_spec2.argv and "0" in l_spec2.argv

    # 2. Strata JSON config includes sampling, reasoning, and mmproj
    st_spec = registry.get("strata:baseline").build_launch_spec(
        slot, artifact, bin_file, 18080, hw, tmp_path / "s3", None, {}
    )
    st_cfg = json.loads(st_spec.synthesized_files["engine_config.json"])
    assert st_cfg["models"][0]["sampling"]["temperature"] == 0.25
    assert st_cfg["models"][0]["reasoning"] == {"enabled": True, "effort": "high"}
    assert st_cfg["models"][0]["mmproj"] == str(mmproj_file.resolve())

    # 3. NInfer TOML includes [sampling], reasoning_effort, mmproj_path, and ro_bind
    ni_spec = registry.get("ninfer:official").build_launch_spec(
        slot, artifact, bin_file, 18080, hw, tmp_path / "s4", None, {}
    )
    ni_toml = ni_spec.synthesized_files["engine_config.toml"]
    assert "[sampling]" in ni_toml
    assert "temperature = 0.25" in ni_toml
    assert 'reasoning_effort = "high"' in ni_toml
    assert str(mmproj_file.resolve()) in ni_spec.ro_bind_paths

    # 4. ExLlamaV3 YAML includes sampling, reasoning_effort, and mmproj_path
    tabby_venv = tmp_path / "tabby_venv"
    tabby_py = tabby_venv / "bin" / "python"
    tabby_py.parent.mkdir(parents=True, exist_ok=True)
    tabby_py.write_text("#!/bin/sh\n", encoding="utf-8")
    (tabby_venv / "src").mkdir(parents=True, exist_ok=True)
    (tabby_venv / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    ex_spec = registry.get("exllamav3:tabbyapi").build_launch_spec(
        slot, artifact, tabby_py, 18080, hw, tmp_path / "s5", None, {}
    )
    ex_cfg = yaml.safe_load(ex_spec.synthesized_files["config.yml"])
    assert ex_cfg["sampling"]["temperature"] == 0.25
    assert ex_cfg["model"]["reasoning_effort"] == "high"
    assert ex_cfg["model"]["mmproj_path"] == str(mmproj_file.resolve())

    # 5. Router compiler skips roles with api_exposed=False while keeping api_exposed=True
    settings = SettingsConfig(
        role_definitions=[
            RoleDefinition(id="coding", label="Coding", api_exposed=True),
            RoleDefinition(id="experimental", label="Experimental", api_exposed=False),
        ]
    )
    roles = RolesConfig(
        active_mode="daily_driver",
        modes={
            "daily_driver": RigMode(
                label="Daily",
                roles={"coding": "qwen3-coding", "experimental": "qwen3-coding"},
            )
        },
    )
    compiled = compile_llama_swap_config(
        workspace=ws, hw=hw, slots=[slot], roles=roles, settings=settings
    )
    pins = compiled.config["profiles"]["daily_driver"]["pins"]
    assert pins == {"coding": "qwen3-coding"}
    assert "experimental" not in pins


def test_put_preservation_matrix_ui_normalization_and_adapter_formats(tmp_path: Path) -> None:
    """Regression tests for PUT field preservation, MatrixRow snake_case normalization, and AdapterMeta formats."""
    from chassis.core.models import VirtualAlias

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
        # 1. PUT /api/v1/settings without `selected_engines` preserves existing `selected_engines`
        s_init = client.get("/api/v1/settings").json()
        s_init["selected_engines"] = ["llama.cpp:llamAmpere", "strata:basalt-ampere"]
        assert client.put("/api/v1/settings", json=s_init).status_code == 200

        s_partial = dict(s_init)
        s_partial.pop("selected_engines")
        s_partial["ui_theme"] = "nord"
        s_saved = client.put("/api/v1/settings", json=s_partial).json()
        assert s_saved["ui_theme"] == "nord"
        assert s_saved["selected_engines"] == ["llama.cpp:llamAmpere", "strata:basalt-ampere"]

        # 2. PUT /api/v1/slots/{id} without `virtual_aliases` preserves existing `virtual_aliases`
        art_id = client.post("/api/v1/artifacts/scan").json()["artifacts"][0]["artifact_id"]
        gpu0 = client.get("/api/v1/hardware").json()["gpus"][0]
        slot = SlotConfig(
            slot_id="qwen3-va-test",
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
            virtual_aliases=[
                VirtualAlias(alias_id="qwen3:thinking", set_params={"chat_template_kwargs": {"enable_thinking": True}})
            ],
        )
        assert client.post("/api/v1/slots", json=slot.model_dump(mode="json")).status_code == 201

        slot_payload = slot.model_dump(mode="json")
        slot_payload.pop("virtual_aliases")
        slot_payload["starred"] = True
        updated = client.put("/api/v1/slots/qwen3-va-test", json=slot_payload).json()
        assert updated["starred"] is True
        assert len(updated["virtual_aliases"]) == 1
        assert updated["virtual_aliases"][0]["alias_id"] == "qwen3:thinking"

        # 3. POST /api/v1/matrix/import returns UI snake_case fields alongside spreadsheet columns
        csv_body = (
            "GPU(s),VRAM (GiB),System RAM (GiB),PCIe/P2P,OS & Driver,Model (Repo + SHA),Quant,"
            "Engine & Variant,Version,Offload Mode,Quality Shortcuts,Context (n_ctx),Parallel,"
            "Prompt Fill,KV Quant,Power Cap (W),Cold TTFT (ms),Prefill (tok/s),Decode (tok/s),"
            "Peak VRAM (MiB),Peak RAM (MiB),tok/s/W,Sanity Pass\n"
            "RTX 3090,24.0,64.0,Gen4x16/P2P=no,Linux / 575,Qwen3-27B (abcdef012345),Q6_K,"
            "llama.cpp:llamAmpere,v0.9.3,vram_only,none,32768,1,16384,sjkvarn4,300,210.5,1420.0,62.4,"
            "19200,512,0.208,PASS\n"
        )
        imp = client.post("/api/v1/matrix/import", json={"content": csv_body, "format": "csv"}).json()
        assert imp["count"] == 1
        row = imp["rows"][0]
        assert row["model"] == "Qwen3-27B (abcdef012345)"
        assert row["artifact_sha256"] == "abcdef012345"
        assert row["engine"] == "llama.cpp:llamAmpere"
        assert row["decode_tps"] == 62.4
        assert row["prefill_tps"] == 1420.0
        assert row["sanity_pass"] is True
        assert row["n_ctx"] == 32768

        # 4. GET /api/v1/updates exposes supported_formats for all adapters including Strata forks
        adapters = {a["component"]: a for a in client.get("/api/v1/updates").json()["adapters"]}
        assert "gguf" in adapters["strata:PolyStrata"]["supported_formats"]
        assert "strata" in adapters["strata:PolyStrata"]["supported_formats"]
        assert "basalt" in adapters["strata:basalt-ampere"]["supported_formats"]
        assert "exl3" in adapters["exllamav3:tabbyapi"]["supported_formats"]

        # 5. POST /api/v1/slots/{slot_id}/recalibrate rejects missing binary with 409 (no orphan run),
        #    then queues a calibration run and clears drift_reasons once the engine binary is pinned.
        recal_missing = client.post("/api/v1/slots/qwen3-va-test/recalibrate")
        assert recal_missing.status_code == 409
        assert client.get("/api/v1/benchmarks/runs").json() == []

        stub_bin = ws.root / "data" / "bin" / "llama-server-stub"
        stub_bin.parent.mkdir(parents=True, exist_ok=True)
        stub_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub_bin.chmod(0o755)
        from chassis.core.config_store import ConfigStore
        from chassis.core.models import ComponentLock

        cstore = ConfigStore(ws)
        ulock = cstore.load_upstream_lock()
        ulock.components["llama.cpp:baseline"] = ComponentLock(
            active_version="local",
            local_binary=str(stub_bin),
        )
        cstore.save_upstream_lock(ulock)

        recal = client.post("/api/v1/slots/qwen3-va-test/recalibrate")
        assert recal.status_code == 202
        recal_data = recal.json()
        assert recal_data["slot_id"] == "qwen3-va-test"
        assert recal_data["status"] == "queued"
        assert recal_data["run_id"]
        slot_after = client.get("/api/v1/slots/qwen3-va-test").json()
        assert slot_after["status"] == "uncalibrated"
        assert slot_after["drift_reasons"] == []
