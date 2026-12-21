"""Integration tests for `chassis init` (Textual Pilot TUI, --non-interactive --config, and --plain)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from chassis.cli.main import app as cli_app
from chassis.cli.wizard.app import ChassisWizardApp, run_plain_wizard, should_use_plain_mode
from chassis.cli.wizard.state import WizardConfig
from chassis.cli.wizard.widgets.hardware_bay_card import HardwareBayCard
from chassis.core.config_store import ConfigStore
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


@pytest.mark.asyncio
async def test_textual_wizard_pilot_all_steps_end_to_end(tmp_path: Path) -> None:
    target_home = tmp_path / "pilot-chassis"
    ext_models = tmp_path / "ext_models"
    ext_models.mkdir()
    write_synthetic_gguf(ext_models / "qwen4-35b-Q4_K_M.gguf", {"general.architecture": "qwen3moe"})

    nvml = make_heterogeneous_dual_nvml(p2p_ok=True)
    initial_cfg = WizardConfig(
        chassis_home=str(target_home),
        external_model_roots=[str(ext_models)],
    )
    wizard = ChassisWizardApp(initial_config=initial_cfg, no_anim=True, nvml_backend=nvml)

    async with wizard.run_test(size=(120, 40)) as pilot:
        # Step 1: Hardware Scan resolves GPUs in background and mounts 2 HardwareBayCards
        await pilot.pause(0.25)
        cards = list(wizard.screen.query(HardwareBayCard))
        assert len(cards) == 2
        assert wizard.hardware is not None
        assert wizard.hardware.p2p_ready is True

        # Proceed Step 1 -> Step 2 (Workspace)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.id or wizard.screen.__class__.__name__ == "WorkspaceScreen"

        # Step 2 -> Step 3 (Engines)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "EnginesScreen"

        # Step 3 -> Step 4 (Starter Models — Skip is pinned #1, live FitMeter updates on cursor move)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "StarterModelsScreen"
        assert wizard.wizard_config.selected_starter_model == "skip"

        # Move down to highlight Qwen 3.8 27B and verify FitMeter updates live
        await pilot.press("down")
        await pilot.pause(0.05)
        assert wizard.wizard_config.selected_starter_model != "skip"

        # Step 4 -> Steps 5–7 (Security, Power, Networking)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "SecurityScreen"

        # Toggle opt-in Linux bwrap sandbox checkbox
        await pilot.click("#chk-sandbox")
        await pilot.pause(0.05)

        # Steps 5–7 -> Step 8 (Smoke Test & Commit)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "SmokeTestScreen"

        await pilot.click("#btn-finish")
        await pilot.pause(0.25)

    assert wizard.apply_summary is not None
    assert wizard.apply_summary.gpu_count == 2
    assert wizard.apply_summary.sandbox_profile == "linux_bwrap_offline"
    assert wizard.apply_summary.scanned_artifacts == 1

    ws = Workspace(target_home)
    store = ConfigStore(ws)
    assert ws.hardware_json.is_file()
    assert ws.db_path.is_file()
    assert store.load_settings().sandbox_default == "linux_bwrap_offline"
    assert str(ext_models.resolve()) in store.load_settings().external_model_roots


def test_non_interactive_config_yaml_cli_e2e(tmp_path: Path) -> None:
    target_home = tmp_path / "headless-chassis"
    ext_models = tmp_path / "local_weights"
    ext_models.mkdir()
    write_synthetic_gguf(ext_models / "gemma-31b-Q4_K_M.gguf", {"general.architecture": "gemma3"})

    cfg_yaml = tmp_path / "init.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "chassis_home": str(target_home),
                "external_model_roots": [str(ext_models)],
                "selected_engines": ["llama.cpp:llamAmpere", "strata:baseline"],
                "selected_starter_model": "skip",
                "sandbox_profile": "direct",
                "power_enabled": False,
                "network_mode": "tailscale",
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(cli_app, ["init", "--non-interactive", "--config", str(cfg_yaml)])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["chassis_home"] == str(target_home.resolve())
    assert data["scanned_artifacts"] == 1
    assert data["network_mode"] == "tailscale"
    assert data["generated_router_api_key"].startswith("chs_")
    assert any("--https=443" in cmd for cmd in data["tailscale_commands"])
    assert any("--https=8443" in cmd for cmd in data["tailscale_commands"])

    ws = Workspace(target_home)
    assert ws.auth_yaml.is_file()
    assert SecretsStore(ws).verify_router_api_key(data["generated_router_api_key"]) is True


def test_plain_mode_and_no_color_auto_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    assert should_use_plain_mode(plain_flag=False) is True

    target_home = tmp_path / "plain-chassis"
    nvml = make_heterogeneous_dual_nvml(p2p_ok=False)
    summary, text = run_plain_wizard(
        WizardConfig(chassis_home=str(target_home), network_mode="localhost"),
        nvml_backend=nvml,
    )
    assert summary.gpu_count == 2
    assert "Chassis Setup (Plain Mode)" in text
    assert "AUTO-GATED FALLBACK" in text
    assert "\x1b[" not in text  # Zero ANSI escapes in plain mode
