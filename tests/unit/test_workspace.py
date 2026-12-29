"""Unit tests for Workspace layout, uv confinement, and atomic ConfigStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import ComponentLock, ComponentVersion, UpstreamLock
from chassis.core.workspace import Workspace, WorkspaceError


def test_workspace_ensure_layout_and_uv_confinement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chassis_home = tmp_path / "my-chassis"
    monkeypatch.setenv("CHASSIS_HOME", str(chassis_home))

    ws = Workspace()
    assert ws.root == chassis_home.resolve()
    ws.ensure_layout()

    for expected_dir in [
        ws.config_dir,
        ws.configs_dir,
        ws.bench_profiles_dir,
        ws.plugins_dir,
        ws.bin_pkg_dir,
        ws.python_dir,
        ws.venvs_dir,
        ws.models_dir,
        ws.templates_dir,
        ws.loras_dir,
        ws.db_dir,
        ws.uv_cache_dir,
        ws.hf_cache_dir,
        ws.prompt_cache_dir,
        ws.logs_dir,
        ws.runtime_dir,
    ]:
        assert expected_dir.is_dir()

    uv_env = ws.uv_env({"PATH": "/usr/bin"})
    assert uv_env["UV_PYTHON_INSTALL_DIR"] == str(ws.python_dir)
    assert uv_env["UV_CACHE_DIR"] == str(ws.uv_cache_dir)
    assert uv_env["CHASSIS_HOME"] == str(ws.root)
    assert uv_env["PATH"] == "/usr/bin"


def test_resolve_component_binary_no_symlinks_and_confinement(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    lock = UpstreamLock(
        components={
            "llama-swap": ComponentLock(
                repo="mostlygeek/llama-swap",
                active_version="v284",
                versions={
                    "v284": ComponentVersion(
                        platform="linux-amd64",
                        asset="llama-swap.tar.gz",
                        url="https://example.invalid/llama-swap.tar.gz",
                        sha256="a" * 64,
                        install_dir="data/bin/pkg/llama-swap/v284",
                        binary_relpath="llama-swap",
                    )
                },
            ),
            "escaped": ComponentLock(
                active_version="v1",
                versions={
                    "v1": ComponentVersion(
                        platform="linux-amd64",
                        asset="bad.tar.gz",
                        url="https://example.invalid/bad.tar.gz",
                        sha256="b" * 64,
                        install_dir="config",
                        binary_relpath="../secrets.env",
                    )
                },
            ),
        }
    )

    resolved = ws.resolve_component_binary(lock, "llama-swap")
    assert resolved == (ws.bin_pkg_dir / "llama-swap" / "v284" / "llama-swap").resolve()

    with pytest.raises(WorkspaceError, match="escapes confined"):
        ws.resolve_component_binary(lock, "escaped")


def test_config_store_atomic_roundtrip(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    settings = store.load_settings()
    assert settings.daemon_host == "127.0.0.1"
    assert settings.daemon_port == 8420
    assert settings.router_port == 8080

    settings.display_gpu_headroom_mib = 1536
    store.save_settings(settings)
    reloaded = store.load_settings()
    assert reloaded.display_gpu_headroom_mib == 1536
    # Ensure no leftover .tmp files
    assert not list(ws.config_dir.glob("*.tmp.*"))
