"""Chassis `init` Textual TUI App, `--plain` non-TTY runner, and `--non-interactive --config` runner."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from textual.app import App

from chassis.cli.wizard.screens.engines import EnginesScreen
from chassis.cli.wizard.screens.hardware_scan import HardwareScanScreen
from chassis.cli.wizard.screens.security import SecurityScreen
from chassis.cli.wizard.screens.smoke_test import SmokeTestScreen
from chassis.cli.wizard.screens.starter_models import StarterModelsScreen
from chassis.cli.wizard.screens.workspace import WorkspaceScreen
from chassis.cli.wizard.state import (
    WizardApplySummary,
    WizardConfig,
    apply_wizard_config_sync,
    load_wizard_config_yaml,
)
from chassis.cli.wizard.widgets.hardware_bay_card import render_gpu_bay_text, render_p2p_bridge_text
from chassis.core.models import HardwareProfile
from chassis.hardware.probe import probe_hardware


def should_use_plain_mode(*, plain_flag: bool = False) -> bool:
    """Auto-enable plain mode when `--plain`, `NO_COLOR`, or non-TTY stdout/stdin is detected."""
    if plain_flag:
        return True
    if os.environ.get("NO_COLOR"):
        return True
    return not (sys.stdout.isatty() and sys.stdin.isatty())


class ChassisWizardApp(App[WizardApplySummary | None]):
    """Interactive 8-step animated Textual setup wizard for `chassis init`."""

    TITLE = "Chassis Setup Wizard"
    CSS = """
    .wizard-body {
        padding: 1 2;
        height: 1fr;
    }
    .step-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .bay-card {
        border: round $primary;
        padding: 0 1;
        margin-bottom: 1;
    }
    .p2p-bridge {
        color: $success;
        margin-bottom: 1;
    }
    .nav-bar {
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    .nav-bar Button {
        margin-left: 1;
    }
    #fit-meter, #tachometer {
        border: round $secondary;
        padding: 0 1;
        margin-top: 1;
    }
    """

    SCREENS = {
        "hardware_scan": HardwareScanScreen,
        "workspace": WorkspaceScreen,
        "engines": EnginesScreen,
        "starter_models": StarterModelsScreen,
        "security": SecurityScreen,
        "smoke_test": SmokeTestScreen,
    }

    BINDINGS = [("q", "quit", "Quit")]

    def __init__(
        self,
        *,
        initial_config: WizardConfig | None = None,
        no_anim: bool = False,
        nvml_backend: Any | None = None,
    ) -> None:
        super().__init__()
        self.wizard_config: WizardConfig = initial_config or WizardConfig()
        self.no_anim: bool = no_anim
        self.nvml_backend: Any | None = nvml_backend
        self.hardware: HardwareProfile | None = None
        self.apply_summary: WizardApplySummary | None = None

    def on_mount(self) -> None:
        self.push_screen("hardware_scan")


def run_plain_wizard(
    cfg: WizardConfig,
    *,
    nvml_backend: Any | None = None,
) -> tuple[WizardApplySummary, str]:
    """Deterministic plain-text setup flow (auto-used on NO_COLOR or non-TTY pipes)."""
    hw = probe_hardware(nvml_backend=nvml_backend)
    summary = apply_wizard_config_sync(cfg, hardware=hw, nvml_backend=nvml_backend)

    lines: list[str] = [
        "=== Chassis Setup (Plain Mode) ===",
        f"CHASSIS_HOME: {summary.chassis_home}",
        f"OS: {hw.os_name} | Driver: {hw.driver_version or 'none'} | CUDA: {hw.cuda_version or 'n/a'}",
        f"Host RAM: {hw.host_memory.ram_usable_mib / 1024:.1f} GiB usable",
    ]
    for gpu in hw.gpus:
        lines.append(render_gpu_bay_text(gpu))
    lines.append(render_p2p_bridge_text(hw))
    lines.append(f"Selected engines: {', '.join(summary.selected_engines)}")
    lines.append(f"Starter model: {summary.selected_starter_model}")
    lines.append(f"Sandbox: {summary.sandbox_profile} | Network: {summary.network_mode}")
    lines.append(f"Scanned artifacts: {summary.scanned_artifacts}")
    if summary.generated_router_api_key:
        lines.append(f"Router API Key: {summary.generated_router_api_key}")
    for cmd in summary.tailscale_commands:
        lines.append(f"Tailscale Serve: {cmd}")
    return summary, "\n".join(lines) + "\n"


def run_non_interactive_wizard(
    config_path: Path | None,
    *,
    chassis_home: Path | None = None,
    nvml_backend: Any | None = None,
) -> WizardApplySummary:
    """Headless `--non-interactive --config <yaml>` setup entrypoint for automation & coding agents."""
    cfg = load_wizard_config_yaml(config_path) if config_path is not None else WizardConfig()
    if chassis_home is not None:
        cfg.chassis_home = str(chassis_home)
    return apply_wizard_config_sync(cfg, nvml_backend=nvml_backend)
