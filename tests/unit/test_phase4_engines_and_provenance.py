"""Unit tests for Phase 4.2a: github_release provisioning, async install jobs, custom manifest CRUD, diff helpers, uv_venv staging, and provenance updates."""

from __future__ import annotations

import stat
import sys
import tarfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.hashing import sha256_file
from chassis.core.models import (
    ComponentLock,
    KvQuant,
    SamplerSettings,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
    UpstreamLock,
    VirtualAlias,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.ecosystem.provenance import resolve_provenance_snapshot
from chassis.engines.provisioner import (
    EngineProvisioner,
    _match_release_asset,
    _parse_checksum_text,
)
from chassis.engines.registry import build_default_registry, build_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.updates.diff import diff_config_schema, diff_engine_flags
from chassis.updates.fetcher import ReleaseInfo, stage_uv_venv_candidate
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def _make_fake_release_tar(tmp_path: Path, binary_name: str = "strata-server") -> tuple[Path, str]:
    src_dir = tmp_path / "rel_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    bin_path = src_dir / binary_name
    bin_path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    tar_path = tmp_path / f"{binary_name}-linux-amd64.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bin_path, arcname=binary_name)
    return tar_path, sha256_file(tar_path)


# ---------------------------------------------------------------------------
# 1. EngineProvisioner github_release strategy
# ---------------------------------------------------------------------------


def test_match_release_asset_and_checksum_parser() -> None:
    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    assets = [
        {"name": "app-windows-amd64.zip", "url": "https://example.invalid/win.zip"},
        {"name": "app-linux-cuda-12.tar.gz", "url": "https://example.invalid/linux-cuda.tar.gz"},
    ]
    patterns = {
        "linux-cuda": "*linux*cuda*.tar.gz",
        "windows-amd64": "*windows*amd64*.zip",
    }
    matched = _match_release_asset(assets, patterns, hw)
    assert matched is not None
    assert matched["name"] == "app-linux-cuda-12.tar.gz"

    digest = "a" * 64
    text = f"{'b' * 64}  other.tar.gz\n{digest}  app-linux-cuda-12.tar.gz\n"
    assert _parse_checksum_text(text, "app-linux-cuda-12.tar.gz") == digest
    assert _parse_checksum_text(f"{digest}\n", "app-linux-cuda-12.tar.gz") == digest


@pytest.mark.asyncio
async def test_provisioner_github_release_verifies_digest_and_stages(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = probe_hardware(nvml_backend=make_single_3090_nvml())

    # Write a minimal custom engine with ONLY a github_release strategy
    custom_dir = ws.engines_dir / "customgh"
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / "bin.yaml").write_text(
        """schema_version: 1
id: "customgh:bin"
display_name: "Custom GH"
provisioning:
  repo: "example/customgh"
  binary_names: ["customgh-server"]
  binary_relpath:
    linux: "customgh-server"
    windows: "customgh-server.exe"
  strategies:
    - method: "github_release"
      asset_patterns:
        linux-cuda: "*linux*amd64*.tar.gz"
        linux-amd64: "*linux*amd64*.tar.gz"
""",
        encoding="utf-8",
    )
    registry = build_registry(ws)
    tar_path, digest = _make_fake_release_tar(tmp_path, "customgh-server")

    fake_release = ReleaseInfo(
        component="customgh:bin",
        repo="example/customgh",
        version="v1.2.3",
        release_notes="test release",
        assets=[
            {
                "name": tar_path.name,
                "url": str(tar_path),
                "size": tar_path.stat().st_size,
                "digest": f"sha256:{digest}",
            }
        ],
    )

    prov = EngineProvisioner(ws, store, registry=registry)
    with patch("chassis.engines.provisioner.fetch_github_release", new=AsyncMock(return_value=fake_release)):
        res = await prov.provision_component("customgh:bin", hw)

    assert res.status == "done"
    assert res.version == "v1.2.3"
    assert res.binary_path is not None
    assert Path(res.binary_path).is_file()
    lock = store.load_upstream_lock()
    assert lock.components["customgh:bin"].active_version == "v1.2.3"
    assert lock.components["customgh:bin"].versions["v1.2.3"].sha256 == digest

    # Mismatched SHA-256 digest MUST fail verification
    bad_release = ReleaseInfo(
        component="customgh:bin",
        repo="example/customgh",
        version="v1.2.4",
        release_notes="bad digest",
        assets=[
            {
                "name": tar_path.name,
                "url": str(tar_path),
                "size": tar_path.stat().st_size,
                "digest": f"sha256:{'0' * 64}",
            }
        ],
    )
    with patch("chassis.engines.provisioner.fetch_github_release", new=AsyncMock(return_value=bad_release)):
        bad_res = await prov.provision_component("customgh:bin", hw)

    assert bad_res.status == "failed"
    assert "SHA-256 mismatch" in bad_res.detail


# ---------------------------------------------------------------------------
# 2. Engines API: no duplicate /resolved, async install jobs, custom CRUD
# ---------------------------------------------------------------------------


def test_engines_api_async_install_jobs_custom_crud_and_no_duplicate_resolved(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )
    headers = {"Origin": "http://127.0.0.1:8420"}

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # 1. Duplicate /resolved route must be gone
        route_paths = {r.path for r in app.routes if hasattr(r, "path")}
        assert "/api/v1/engines/{engine_id:path}/resolved" not in route_paths

        # 2. Async install job returns 202 and completes in background
        r_inst = client.post(
            "/api/v1/engines/llama.cpp:baseline/install",
            json={"existing_binary": str(fake_bin)},
            headers=headers,
        )
        assert r_inst.status_code == 202
        inst_body = r_inst.json()
        job_id = inst_body["job_id"]
        assert inst_body["engine_id"] == "llama.cpp:baseline"
        assert inst_body["status"] in {"queued", "running", "skipped", "done"}

        final_job: dict[str, Any] = {}
        for _ in range(50):
            r_job = client.get(f"/api/v1/engines/jobs/{job_id}")
            assert r_job.status_code == 200
            final_job = r_job.json()
            if final_job["status"] in {"done", "skipped", "warn", "failed"}:
                break
            time.sleep(0.05)

        assert final_job["status"] == "skipped"
        assert final_job["result"]["binary_path"] == str(fake_bin.resolve())

        r_jobs = client.get("/api/v1/engines/jobs")
        assert r_jobs.status_code == 200
        assert any(j["job_id"] == job_id for j in r_jobs.json()["jobs"])

        # 3. Custom manifest PUT / update / DELETE + hot reload
        yaml_doc = """schema_version: 1
id: "llama.cpp:custom_test"
extends: "llama.cpp:baseline"
display_name: "Custom Test Fork"
description: "Created via API"
"""
        r_put = client.put(
            "/api/v1/engines/custom/llama.cpp:custom_test",
            json={"yaml_content": yaml_doc},
            headers=headers,
        )
        assert r_put.status_code == 200
        assert r_put.json()["created"] is True
        assert (ws.engines_dir / "llama.cpp" / "custom_test.yaml").is_file()
        assert client.get("/api/v1/engines/llama.cpp:custom_test").status_code == 200

        # Path traversal & python_hook rejected
        r_trav = client.put(
            "/api/v1/engines/custom/..:evil",
            json={"yaml_content": 'id: "..:evil"\n'},
            headers=headers,
        )
        assert r_trav.status_code == 400

        r_hook = client.put(
            "/api/v1/engines/custom/llama.cpp:hooked",
            json={"yaml_content": 'id: "llama.cpp:hooked"\nlaunch:\n  python_hook: "evil:run"\n'},
            headers=headers,
        )
        assert r_hook.status_code == 400

        # Delete custom manifest
        r_del = client.delete("/api/v1/engines/custom/llama.cpp:custom_test", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert not (ws.engines_dir / "llama.cpp" / "custom_test.yaml").exists()
        remaining_ids = {e["id"] for e in client.get("/api/v1/engines").json()["engines"]}
        assert "llama.cpp:custom_test" not in remaining_ids

        # Plugin token rejected on custom PUT/DELETE
        app.state.chassis.plugin_tokens["plug_tok"] = {"router:read"}
        plug_headers = {"Authorization": "Bearer plug_tok"}
        assert client.put(
            "/api/v1/engines/custom/llama.cpp:forbidden",
            json={"yaml_content": 'id: "llama.cpp:forbidden"\n'},
            headers=plug_headers,
        ).status_code == 403
        assert client.delete(
            "/api/v1/engines/custom/llama.cpp:forbidden",
            headers=plug_headers,
        ).status_code == 403


# ---------------------------------------------------------------------------
# 3. updates/diff.py: auto-derived required_flags + diff_config_schema
# ---------------------------------------------------------------------------


def test_diff_engine_flags_derives_required_flags_from_manifest(tmp_path: Path) -> None:
    registry = build_default_registry()
    adapter = registry.get("llama.cpp:baseline")
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("", encoding="utf-8")

    # Omit required_flags so diff_engine_flags derives them from manifest
    with patch.object(adapter, "list_supported_flags", return_value={"--host"}):
        report = diff_engine_flags(
            adapter=adapter,
            active_binary=None,
            candidate_binary=fake_bin,
        )
    assert not report.passed
    assert report.breaking_removed_flags
    # Both diagnostics.required_help_flags (--port) and static launch flags (--jinja, --parallel) are caught
    expected_from_manifest = set(adapter.manifest.diagnostics.required_help_flags)
    assert expected_from_manifest.issubset(set(report.breaking_removed_flags))
    assert "--jinja" in report.breaking_removed_flags
    assert "--parallel" in report.breaking_removed_flags


def test_diff_config_schema_detects_added_removed_and_type_changes() -> None:
    old_cfg = {
        "port": 8080,
        "debug": False,
        "old_key": "value",
        "nested": {"a": 1, "b": "text"},
    }
    new_cfg = {
        "port": 8080,
        "debug": 1,  # bool -> int type change
        "new_key": True,
        "nested": {"a": 1, "c": 3.5},
    }
    diff = diff_config_schema(old_cfg, new_cfg)
    assert diff["passed"] is False
    assert diff["added_keys"] == ["nested.c", "new_key"]
    assert diff["removed_keys"] == ["nested.b", "old_key"]
    assert diff["type_changed_keys"] == [{"key": "debug", "old_type": "bool", "new_type": "int"}]

    clean = diff_config_schema({"a": 1}, {"a": 2, "b": "new"})
    assert clean["passed"] is True


# ---------------------------------------------------------------------------
# 4. updates/fetcher.py: stage_uv_venv_candidate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage_uv_venv_candidate(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    fake_uv = tmp_path / "fake_uv.py"
    fake_uv.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == 'venv':\n"
        "    target = Path(args[-1])\n"
        "    py = target / 'bin' / 'python'\n"
        "    py.parent.mkdir(parents=True, exist_ok=True)\n"
        "    py.write_text('#!/bin/sh\\necho python\\n', encoding='utf-8')\n"
        "    py.chmod(0o755)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    staged = await stage_uv_venv_candidate(
        workspace=ws,
        component="vllm:baseline",
        version="v0.8.0",
        packages=["vllm==0.8.0"],
        python_version="3.12",
        uv_bin=str(fake_uv),
    )
    assert staged.install_dir == "data/venvs/vllm_baseline/v0.8.0"
    assert staged.binary_path.is_file()
    assert staged.sha256 == sha256_file(staged.binary_path)
    assert len(staged.sha256) == 64


# ---------------------------------------------------------------------------
# 5. ecosystem/provenance.py updates
# ---------------------------------------------------------------------------


def test_provenance_records_sampler_reasoning_companions_local_bin_and_content_sha256(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)

    write_synthetic_gguf(
        ws.models_dir / "test-model-Q4_K_M.gguf",
        {"general.architecture": "llama", "general.file_type": 15},
    )
    art_reg = ArtifactRegistry(ws, store)
    # Unverified scan (compute_sha256=False) -> content_sha256 must be None!
    art = art_reg.scan(compute_sha256=False)[0]

    local_bin = tmp_path / "my-llama-server"
    local_bin.write_bytes(b"fake-binary-bytes-for-sha256")
    store.save_upstream_lock(
        UpstreamLock(
            components={
                "llama.cpp:baseline": ComponentLock(
                    local_binary=str(local_bin),
                )
            }
        )
    )

    slot = SlotConfig(
        slot_id="prov-slot",
        status="ready",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        reasoning_mode="high",
        sampler=SamplerSettings(temperature=0.6, top_p=0.95),
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id=hw.gpus[0].pci_bus_id, gpu_uuid=hw.gpus[0].gpu_uuid)],
        ),
        runtime=SlotRuntime(
            n_ctx=8192,
            parallel=1,
            kv_quant=KvQuant(k="q8_0", v="q8_0"),
            mmproj_path="/models/mmproj.gguf",
            drafter_path="/models/drafter.gguf",
            strip_params=["frequency_penalty"],
        ),
        virtual_aliases=[
            VirtualAlias(
                alias_id="prov-alias",
                strip_params=["top_p"],  # ignored on VirtualAlias; must NOT appear in runtime.strip_params
                set_params={"temperature": 0.2},
            )
        ],
    )
    store.save_slot(slot)

    snap = resolve_provenance_snapshot(
        "prov-alias",
        workspace=ws,
        config_store=store,
        artifact_registry=art_reg,
        template_registry=ChatTemplateRegistry(ws),
        lora_registry=LoraRegistry(ws),
        registry=build_default_registry(),
        hw=hw,
    )

    assert snap["artifact"]["content_sha256"] is None
    assert snap["artifact"]["sha256"] is None
    assert snap["engine"]["local_binary"] == str(local_bin)
    assert snap["engine"]["binary_sha256"] == sha256_file(local_bin)
    assert snap["runtime"]["reasoning_mode"] == "high"
    assert snap["runtime"]["sampler"]["temperature"] == 0.6
    assert snap["runtime"]["sampler"]["top_p"] == 0.95
    assert snap["runtime"]["mmproj_path"] == "/models/mmproj.gguf"
    assert snap["runtime"]["drafter_path"] == "/models/drafter.gguf"
    assert snap["runtime"]["strip_params"] == ["frequency_penalty"]
