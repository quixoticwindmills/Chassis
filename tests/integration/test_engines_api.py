"""Integration tests for canonical `/api/v1/engines/*` API routes and plugin-token security boundaries."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def test_engines_api_crud_compatibility_fork_and_plugin_token_rejection(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    write_synthetic_gguf(
        ws.models_dir / "Qwen3-32B-Q4_K_M.gguf",
        {"general.architecture": "qwen3", "general.file_type": 15},
    )

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        state = app.state.chassis
        state.artifact_registry.scan(compute_sha256=False)
        arts = state.artifact_registry.list_artifacts()
        assert arts
        art_id = arts[0].artifact_id

        # 1. GET /api/v1/engines + /schema + /{id}
        r_list = client.get("/api/v1/engines")
        assert r_list.status_code == 200
        body = r_list.json()
        engine_ids = {e["id"] for e in body["engines"]}
        assert {"llama.cpp:baseline", "llama.cpp:llamAmpere", "vllm:baseline", "strata:baseline"}.issubset(engine_ids)
        assert body["router_meta"]["repo"] == "mostlygeek/llama-swap"

        r_schema = client.get("/api/v1/engines/schema")
        assert r_schema.status_code == 200
        assert "properties" in r_schema.json()

        r_one = client.get("/api/v1/engines/llama.cpp:llamAmpere")
        assert r_one.status_code == 200
        assert r_one.json()["manifest"]["extends"] == "llama.cpp:baseline"

        # 2. Compatibility ranking on sm_86 rig prefers llamAmpere over baseline
        r_compat = client.post(
            "/api/v1/engines/compatibility",
            json={"artifact_id": art_id, "engine_ids": ["llama.cpp:baseline", "llama.cpp:llamAmpere"]},
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert r_compat.status_code == 200
        ranked = r_compat.json()["results"]
        assert ranked[0]["engine_id"] == "llama.cpp:llamAmpere"
        assert ranked[0]["status"] == "optimal"

        # 3. Validate rejects python_hook over HTTP
        r_val_hook = client.post(
            "/api/v1/engines/validate",
            json={"yaml_content": 'id: "custom:hooked"\nlaunch:\n  python_hook: "evil:run"\n'},
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert r_val_hook.status_code == 200
        assert r_val_hook.json()["valid"] is False

        # 4. Fork & reload
        r_fork = client.post(
            "/api/v1/engines/llama.cpp:baseline/fork",
            json={"new_variant": "ik_test", "repo": "ikawrakow/ik_llama.cpp"},
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert r_fork.status_code == 201
        assert r_fork.json()["id"] == "llama.cpp:ik_test"
        assert (ws.engines_dir / "llama.cpp" / "ik_test.yaml").is_file()

        r_reload = client.post(
            "/api/v1/engines/reload",
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert r_reload.status_code == 200
        assert "llama.cpp:ik_test" in r_reload.json()["engines"]

        # 5. Plugin token MUST be rejected (403) on ALL mutating /api/v1/engines/* routes
        state.plugin_tokens["plug_test_tok"] = {"router:read", "configs:write"}
        plug_headers = {"Authorization": "Bearer plug_test_tok"}

        for method_path, payload in [
            ("/api/v1/engines/validate", {"yaml_content": 'id: "x:y"\n'}),
            ("/api/v1/engines/reload", {}),
            ("/api/v1/engines/llama.cpp:baseline/doctor", {}),
            ("/api/v1/engines/llama.cpp:baseline/install", {}),
            ("/api/v1/engines/llama.cpp:baseline/fork", {"new_variant": "forbidden"}),
        ]:
            resp = client.post(method_path, json=payload, headers=plug_headers)
            assert resp.status_code == 403, f"Expected 403 for plugin token on {method_path}, got {resp.status_code}"
