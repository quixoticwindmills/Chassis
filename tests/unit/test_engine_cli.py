"""Unit tests for `chassis engine` CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from chassis.cli.main import app

runner = CliRunner()


def test_engine_list_table_and_json(tmp_path: Path) -> None:
    res_tbl = runner.invoke(app, ["engine", "list", "--chassis-home", str(tmp_path)])
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "llama.cpp:baseline" in res_tbl.output
    assert "vllm:baseline" in res_tbl.output

    res_json = runner.invoke(app, ["engine", "list", "--chassis-home", str(tmp_path), "--json"])
    assert res_json.exit_code == 0, res_json.output
    rows = json.loads(res_json.output)
    assert isinstance(rows, list)
    ids = {r["id"] for r in rows}
    assert {"llama.cpp:baseline", "llama.cpp:llamAmpere", "vllm:baseline", "strata:baseline"}.issubset(ids)
    sample = next(r for r in rows if r["id"] == "llama.cpp:llamAmpere")
    for key in ("id", "tier", "extends", "default_on_match", "priority", "formats", "matches_hardware"):
        assert key in sample
    assert sample["extends"] == "llama.cpp:baseline"


def test_engine_show_resolved_and_sources(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        ["engine", "show", "llama.cpp:llamAmpere", "--resolved", "--sources", "--chassis-home", str(tmp_path)],
    )
    assert res.exit_code == 0, res.output
    assert "# Sources (load order):" in res.output
    assert "baseline.yaml" in res.output
    assert "llamAmpere.yaml" in res.output
    assert "id: llama.cpp:llamAmpere" in res.output

    res_json = runner.invoke(
        app,
        [
            "engine",
            "show",
            "llama.cpp:llamAmpere",
            "--resolved",
            "--sources",
            "--json",
            "--chassis-home",
            str(tmp_path),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["manifest"]["id"] == "llama.cpp:llamAmpere"
    assert len(payload["sources"]) >= 2

    res_missing = runner.invoke(app, ["engine", "show", "nonexistent:engine", "--chassis-home", str(tmp_path)])
    assert res_missing.exit_code == 1


def test_engine_schema_stdout_and_file(tmp_path: Path) -> None:
    res = runner.invoke(app, ["engine", "schema"])
    assert res.exit_code == 0, res.output
    schema = json.loads(res.output)
    assert schema["title"] == "EngineManifest"
    assert "properties" in schema

    out_file = tmp_path / "schemas" / "engine_manifest.schema.json"
    res_out = runner.invoke(app, ["engine", "schema", "--out", str(out_file)])
    assert res_out.exit_code == 0, res_out.output
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["title"] == "EngineManifest"


def test_engine_fork_creates_valid_manifest(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "engine",
            "fork",
            "llama.cpp:baseline",
            "ik_llama",
            "--chassis-home",
            str(tmp_path),
            "--repo",
            "ikawrakow/ik_llama.cpp",
            "--display-name",
            "ik_llama.cpp",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["id"] == "llama.cpp:ik_llama"
    assert payload["extends"] == "llama.cpp:baseline"

    fork_path = Path(payload["path"])
    assert fork_path == tmp_path / "config" / "engines.d" / "llama.cpp" / "ik_llama.yaml"
    assert fork_path.is_file()
    data = yaml.safe_load(fork_path.read_text(encoding="utf-8"))
    assert data["extends"] == "llama.cpp:baseline"
    assert data["provisioning"]["repo"] == "ikawrakow/ik_llama.cpp"
    assert data["display_name"] == "ik_llama.cpp"

    # Forking again to the same path must fail
    dup = runner.invoke(
        app,
        ["engine", "fork", "llama.cpp:baseline", "ik_llama", "--chassis-home", str(tmp_path)],
    )
    assert dup.exit_code == 1

    # Validating the forked file already inside engines.d/ must succeed (no false duplicate)
    val = runner.invoke(app, ["engine", "validate", str(fork_path), "--chassis-home", str(tmp_path)])
    assert val.exit_code == 0, val.output
    val_payload = json.loads(val.output)
    assert val_payload["valid"] is True
    assert val_payload["id"] == "llama.cpp:ik_llama"


def test_engine_validate_rejects_bad_expression_and_cycle(tmp_path: Path) -> None:
    engines_dir = tmp_path / "config" / "engines.d"
    engines_dir.mkdir(parents=True, exist_ok=True)

    # Disallowed filter in expression
    bad_expr = tmp_path / "bad_expr.yaml"
    bad_expr.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "id": "llama.cpp:bad_expr",
                "extends": "llama.cpp:baseline",
                "launch": {
                    "flag_map": {
                        "custom": ["--flag", "{{ config.runtime.n_ctx | forbidden_filter }}"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_expr = runner.invoke(app, ["engine", "validate", str(bad_expr), "--chassis-home", str(tmp_path)])
    assert res_expr.exit_code == 1
    assert "disallowed filter" in res_expr.output

    # Circular inheritance cycle: a -> b -> a
    a_path = engines_dir / "cycle_a.yaml"
    b_path = engines_dir / "cycle_b.yaml"
    a_path.write_text(
        yaml.safe_dump({"schema_version": 1, "id": "test:a", "extends": "test:b"}),
        encoding="utf-8",
    )
    b_path.write_text(
        yaml.safe_dump({"schema_version": 1, "id": "test:b", "extends": "test:a"}),
        encoding="utf-8",
    )
    res_cycle = runner.invoke(app, ["engine", "validate", str(a_path), "--chassis-home", str(tmp_path)])
    assert res_cycle.exit_code == 1
    assert "Circular" in res_cycle.output


def test_engine_doctor_serializes_pydantic_result(tmp_path: Path, monkeypatch) -> None:
    from chassis.core.config_store import ConfigStore
    from chassis.core.models import (
        ComponentLock,
        ComponentVersion,
        GpuInfo,
        HardwareProfile,
        HostMemoryInfo,
        UpstreamLock,
    )
    from chassis.core.workspace import Workspace
    from chassis.engines.base import DoctorCheck, DoctorResult

    ws = Workspace(tmp_path)
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(
        HardwareProfile(
            os_name="Linux",
            cuda_version="12.6",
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
                )
            ],
            host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
        )
    )
    pkg_dir = ws.bin_pkg_dir / "llama.cpp:baseline" / "v1"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    bin_path = pkg_dir / "llama-server"
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    bin_path.chmod(0o755)
    store.save_upstream_lock(
        UpstreamLock(
            components={
                "llama.cpp:baseline": ComponentLock(
                    active_version="v1",
                    versions={
                        "v1": ComponentVersion(
                            platform="linux-amd64",
                            asset="llama-server",
                            url="local",
                            sha256="0" * 64,
                            install_dir="data/bin/pkg/llama.cpp:baseline/v1",
                            binary_relpath="llama-server",
                        )
                    },
                )
            }
        )
    )

    from chassis.engines.declarative import DeclarativeEngineAdapter

    async def _fake_doctor(self, binary_path, hw):
        return DoctorResult(
            healthy=True,
            summary="ok",
            checks=[DoctorCheck(name="binary_executable", passed=True, message="ok")],
        )

    monkeypatch.setattr(DeclarativeEngineAdapter, "doctor", _fake_doctor)
    res = runner.invoke(app, ["engine", "doctor", "llama.cpp:baseline", "--chassis-home", str(tmp_path)])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["healthy"] is True
    assert payload["checks"][0]["name"] == "binary_executable"


def test_engine_canary_constructs_valid_slot(tmp_path: Path, monkeypatch) -> None:
    from chassis.core.config_store import ConfigStore
    from chassis.core.models import (
        ComponentLock,
        ComponentVersion,
        GpuInfo,
        HardwareProfile,
        HostMemoryInfo,
        ModelArtifact,
        UpstreamLock,
    )
    from chassis.core.workspace import Workspace
    from chassis.library.artifacts import ArtifactRegistry
    from chassis.updates.canary import CanaryReport

    ws = Workspace(tmp_path)
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(
        HardwareProfile(
            os_name="Linux",
            cuda_version="12.6",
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
                )
            ],
            host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
        )
    )
    pkg_dir = ws.bin_pkg_dir / "llama.cpp:baseline" / "v1"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    bin_path = pkg_dir / "llama-server"
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    bin_path.chmod(0o755)
    store.save_upstream_lock(
        UpstreamLock(
            components={
                "llama.cpp:baseline": ComponentLock(
                    active_version="v1",
                    versions={
                        "v1": ComponentVersion(
                            platform="linux-amd64",
                            asset="llama-server",
                            url="local",
                            sha256="0" * 64,
                            install_dir="data/bin/pkg/llama.cpp:baseline/v1",
                            binary_relpath="llama-server",
                        )
                    },
                )
            }
        )
    )
    art = ModelArtifact(
        artifact_id="art-test-1",
        name="TestModel",
        path=str(tmp_path / "model.gguf"),
        format="gguf",
        size_bytes=1024,
        sha256="a" * 64,
    )
    monkeypatch.setattr(ArtifactRegistry, "get_artifact", lambda self, aid: art if aid == "art-test-1" else None)

    captured = {}

    async def _fake_canary(**kwargs):
        captured["config"] = kwargs.get("config") or kwargs.get("slot")
        return CanaryReport(target="llama.cpp:baseline", passed=True)

    monkeypatch.setattr("chassis.cli.main.run_engine_canary", _fake_canary)
    res = runner.invoke(
        app,
        ["engine", "canary", "llama.cpp:baseline", "--artifact", "art-test-1", "--chassis-home", str(tmp_path)],
    )
    assert res.exit_code == 0, res.output
    config = captured["config"]
    assert config.artifact_id == "art-test-1"
    assert len(config.placement.gpus) == 1
    assert config.placement.gpus[0].pool == "gpu0"
    assert config.placement.gpus[0].gpu_uuid == "GPU-3090"
    assert config.placement.gpus[0].pci_bus_id == "0000:09:00.0"
    assert config.runtime.kv_quant.k == config.runtime.kv_quant.v


def test_gui_maps_wildcard_bind_host_for_browser_url(tmp_path: Path, monkeypatch) -> None:
    import webbrowser

    opened_urls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened_urls.append(url) or True)
    monkeypatch.setattr("chassis.cli.main.create_app", lambda workspace: object())
    monkeypatch.setattr("chassis.cli.main.uvicorn.run", lambda *args, **kwargs: None)

    res = runner.invoke(app, ["gui", "--foreground", "--host", "0.0.0.0", "--port", "9420", "--chassis-home", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "http://127.0.0.1:9420" in res.output
    assert "0.0.0.0" not in opened_urls[0]
    assert opened_urls == ["http://127.0.0.1:9420"]
