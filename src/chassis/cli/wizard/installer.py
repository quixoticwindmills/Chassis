"""Thin wizard provisioning facade delegating to the unified manifest-driven EngineProvisioner."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

from chassis.core.config_store import ConfigStore
from chassis.core.models import HardwareProfile
from chassis.core.workspace import Workspace
from chassis.engines.provisioner import (
    EngineProvisioner,
    ProvisionReport,
    ProvisionTaskResult,
    _run_logged_cmd,
)
from chassis.engines.registry import EngineRegistry, build_registry

__all__ = [
    "EngineProvisioner",
    "ProvisionReport",
    "ProvisionTaskResult",
    "clone_and_build_component",
    "describe_component_install_action",
    "ensure_uv_installed",
]


async def ensure_uv_installed(
    *,
    on_log: Callable[[str], None] | None = None,
) -> ProvisionTaskResult:
    """Ensure `uv` is available on PATH (installs via official Astral installer on Linux/macOS if missing)."""
    existing = shutil.which("uv")
    if not existing:
        local_uv = Path.home() / ".local" / "bin" / "uv"
        if local_uv.is_file():
            existing = str(local_uv)
    if existing:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="skipped",
            detail=f"already installed ({existing})",
            binary_path=existing,
        )

    if os.name != "posix":
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="warn",
            detail="uv not found on PATH — install from https://docs.astral.sh/uv/",
        )

    curl = shutil.which("curl")
    if not curl:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="failed",
            detail="curl is required to install uv automatically",
        )

    if on_log:
        on_log("$ curl -LsSf https://astral.sh/uv/install.sh | sh")
    rc, tail = await _run_logged_cmd(
        ["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
        on_log=on_log,
    )
    if rc != 0:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="failed",
            detail=f"uv installer exited with code {rc}: {tail.splitlines()[-1] if tail else ''}",
        )

    installed = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    return ProvisionTaskResult(
        task_id="uv",
        label="uv toolchain",
        status="done",
        detail=f"installed ({installed})",
        binary_path=installed if Path(installed).is_file() else None,
    )


async def clone_and_build_component(
    component_id: str,
    ws: Workspace,
    store: ConfigStore,
    hw: HardwareProfile | None = None,
    *,
    existing_binary: str | None = None,
    registry: EngineRegistry | None = None,
    proxy_url: str | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> ProvisionTaskResult:
    """Provision a component using the unified manifest-driven EngineProvisioner."""
    provisioner = EngineProvisioner(ws, store, registry=registry, proxy_url=proxy_url)
    return await provisioner.provision_component(
        component_id,
        hw,
        existing_binary=existing_binary,
        on_stage=on_stage,
        on_log=on_log,
    )


def describe_component_install_action(
    component_id: str,
    detected_binaries: dict[str, str],
    *,
    registry: EngineRegistry | None = None,
) -> str:
    """Return a concise UI badge describing how a component will be provisioned."""
    if component_id in detected_binaries:
        return "FOUND ON PATH"
    reg = registry or build_registry()
    try:
        manifest = reg.get_component(component_id)
    except KeyError:
        return "manual binary"
    methods = [s.method for s in manifest.provisioning.strategies]
    if not methods:
        return "manual binary"
    if "uv_venv" in methods:
        return "confined uv venv"
    if "git_go" in methods:
        return "git clone + go build"
    if "git_cmake" in methods:
        return "git clone + cmake/CUDA"
    return "git clone + local build"
