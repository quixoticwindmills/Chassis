"""Shared wizard configuration schema and deterministic workspace initializer."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from chassis.core.config_store import ConfigStore, read_yaml
from chassis.core.models import (
    HardwareProfile,
    RigMode,
    RolesConfig,
    SandboxProfile,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry


class WizardConfig(BaseModel):
    """Canonical configuration produced by interactive `chassis init` or `--non-interactive --config`."""

    chassis_home: str | None = None
    external_model_roots: list[str] = Field(default_factory=list)
    selected_engines: list[str] = Field(default_factory=lambda: ["llama.cpp:baseline"])
    selected_starter_model: str = "skip"  # "skip" is always option #1
    sandbox_profile: SandboxProfile = "direct"
    power_enabled: bool = False
    power_psu_cap_w: int | None = None
    network_mode: Literal["localhost", "lan", "tailscale"] = "localhost"
    display_gpu_headroom_mib: int = 1024
    headless_gpu_headroom_mib: int = 256
    run_smoke_test: bool = False


class WizardApplySummary(BaseModel):
    chassis_home: str
    gpu_count: int
    p2p_ready: bool
    external_roots_added: list[str] = Field(default_factory=list)
    scanned_artifacts: int = 0
    selected_engines: list[str] = Field(default_factory=list)
    selected_starter_model: str = "skip"
    sandbox_profile: SandboxProfile = "direct"
    network_mode: str = "localhost"
    generated_router_api_key: str | None = None
    tailscale_commands: list[str] = Field(default_factory=list)


def load_wizard_config_yaml(path: Path) -> WizardConfig:
    data = read_yaml(path)
    return WizardConfig.model_validate(data)


async def apply_wizard_config(
    cfg: WizardConfig,
    *,
    hardware: HardwareProfile | None = None,
    nvml_backend: Any | None = None,
) -> WizardApplySummary:
    """Apply WizardConfig deterministically to `CHASSIS_HOME`, SQLite DB, settings, auth, and roles."""
    ws = Workspace(cfg.chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)

    # 1. Settings
    settings = store.load_settings()
    settings.display_gpu_headroom_mib = cfg.display_gpu_headroom_mib
    settings.headless_gpu_headroom_mib = cfg.headless_gpu_headroom_mib
    settings.sandbox_default = cfg.sandbox_profile
    settings.power_enabled = cfg.power_enabled
    settings.power_psu_cap_w = cfg.power_psu_cap_w
    settings.lan_enabled = cfg.network_mode == "lan"
    settings.tailscale_enabled = cfg.network_mode == "tailscale"
    settings.daemon_host = "127.0.0.1"
    settings.router_host = "0.0.0.0" if cfg.network_mode == "lan" else "127.0.0.1"

    added_roots: list[str] = []
    for raw_root in cfg.external_model_roots:
        p = Path(raw_root).expanduser().resolve()
        if p.is_dir():
            p_str = str(p)
            if p_str not in settings.external_model_roots:
                settings.external_model_roots.append(p_str)
            added_roots.append(p_str)
    store.save_settings(settings)

    # 2. Hardware probe & hardware.json
    hw = hardware or probe_hardware(settings, nvml_backend=nvml_backend)
    store.save_hardware(hw)

    # 3. SQLite WAL migrations
    async with Database(ws.db_path) as db:
        await db.migrate()

    # 4. Networking & auth.yaml key generation for LAN/Tailscale exposure
    generated_key: str | None = None
    if cfg.network_mode in ("lan", "tailscale") and not secrets.load_auth_keys():
        generated_key, _hashed = secrets.add_router_api_key()
        secrets.set_secret("CHASSIS_ROUTER_API_KEY", generated_key)

    ts_cmds: list[str] = []
    if cfg.network_mode == "tailscale":
        ts_cmds = [
            f"tailscale serve --bg --https=443 http://127.0.0.1:{settings.daemon_port}",
            f"tailscale serve --bg --https=8443 http://127.0.0.1:{settings.router_port}",
        ]

    # 5. Default Named Rig Operating Modes (roles.yaml) if missing
    if not ws.roles_yaml.exists():
        store.save_roles(
            RolesConfig(
                active_mode="daily_driver",
                modes={
                    "daily_driver": RigMode(label="Daily Driver", power_profile="balanced", roles={}),
                    "max_throughput": RigMode(label="Max Throughput", power_profile="max", roles={}),
                    "eval_mode": RigMode(
                        label="Eval Mode",
                        power_profile="locked_eval",
                        disable_ttl_eviction=True,
                        roles={},
                    ),
                },
            )
        )

    # 6. Scan managed + zero-copy external model roots
    art_reg = ArtifactRegistry(ws, store)
    scanned = art_reg.scan(compute_sha256=False)

    return WizardApplySummary(
        chassis_home=str(ws.root),
        gpu_count=len(hw.gpus),
        p2p_ready=hw.p2p_ready,
        external_roots_added=added_roots,
        scanned_artifacts=len(scanned),
        selected_engines=list(cfg.selected_engines),
        selected_starter_model=cfg.selected_starter_model,
        sandbox_profile=cfg.sandbox_profile,
        network_mode=cfg.network_mode,
        generated_router_api_key=generated_key,
        tailscale_commands=ts_cmds,
    )


def apply_wizard_config_sync(
    cfg: WizardConfig,
    *,
    hardware: HardwareProfile | None = None,
    nvml_backend: Any | None = None,
) -> WizardApplySummary:
    return asyncio.run(apply_wizard_config(cfg, hardware=hardware, nvml_backend=nvml_backend))
