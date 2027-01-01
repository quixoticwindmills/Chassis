"""Integration tests for `chassis init` (all 8 Textual Pilot TUI screens, --non-interactive --config, and --plain)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from textual.widgets import Button, Input, ProgressBar, SelectionList, Static
from typer.testing import CliRunner

from chassis.cli.main import app as cli_app
from chassis.cli.wizard.app import ChassisWizardApp, run_plain_wizard, should_use_plain_mode
from chassis.cli.wizard.screens.hardware_scan import render_readiness_checklist
from chassis.cli.wizard.state import WizardConfig, apply_wizard_config
from chassis.cli.wizard.widgets.fit_meter import render_fit_meter
from chassis.cli.wizard.widgets.hardware_bay_card import HardwareBayCard
from chassis.core.config_store import ConfigStore
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.hardware.probe import KERNEL_P2P_UNLOCK_URL, REBAR_GUIDE_URL, probe_hardware
from chassis.library.hf_downloader import DownloadResult
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


class _FakeStarterHFClient:
    """Offline fake HF client verifying starter-model download runs only on Step 8 commit."""

    def __init__(self, target_home: Path) -> None:
        self.target_home = target_home
        self.downloads: list[tuple[str, str]] = []

    async def list_repo_files(self, repo_id: str) -> list[dict[str, object]]:
        return [
            {
                "path": "starter-IQ4_XS.gguf",
                "size_bytes": 1024,
                "sha256": None,
            },
            {
                "path": "starter-Q4_K_M.gguf",
                "size_bytes": 1024,
                "sha256": None,
            },
            {
                "path": "starter-Q6_K.gguf",
                "size_bytes": 1024,
                "sha256": None,
            },
        ]

    async def download_file(
        self,
        repo_id: str,
        filename: str,
        *,
        dest_subdir: str | None = None,
        expected_sha256: str | None = None,
    ) -> DownloadResult:
        self.downloads.append((repo_id, filename))
        ws = Workspace(self.target_home)
        dest_dir = ws.models_dir / repo_id.replace("/", "__")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / Path(filename).name
        write_synthetic_gguf(dest_path, {"general.architecture": "qwen3"})
        return DownloadResult(
            repo_id=repo_id,
            filename=filename,
            dest_path=dest_path,
            size_bytes=dest_path.stat().st_size,
            sha256="0" * 64,
            xet_enabled=True,
        )


@pytest.mark.asyncio
async def test_textual_wizard_pilot_all_steps_end_to_end(tmp_path: Path) -> None:
    target_home = tmp_path / "pilot-chassis"
    ext_models = tmp_path / "ext_models"
    ext_models.mkdir()
    write_synthetic_gguf(ext_models / "qwen4-35b-Q4_K_M.gguf", {"general.architecture": "qwen3moe"})
    write_synthetic_gguf(ext_models / "mmproj-qwen4-BF16.gguf", {"general.architecture": "clip"})

    nvml = make_heterogeneous_dual_nvml(p2p_ok=True)
    fake_hf = _FakeStarterHFClient(target_home)
    initial_cfg = WizardConfig(
        chassis_home=str(target_home),
        external_model_roots=[str(ext_models)],
    )
    wizard = ChassisWizardApp(
        initial_config=initial_cfg,
        no_anim=True,
        nvml_backend=nvml,
        hf_client=fake_hf,
        provision_local=False,
    )

    async with wizard.run_test(size=(120, 44)) as pilot:
        # Step 0: Dedicated Title Screen pre-scans hardware and enables Start button
        await pilot.pause(0.25)
        assert wizard.screen.__class__.__name__ == "TitleScreen"
        assert wizard.hardware is not None
        assert wizard.hardware.p2p_ready is True
        await pilot.click("#btn-start")
        await pilot.pause(0.15)

        # Step 1: Machine Registration & Readiness Audit mounts 2 HardwareBayCards + readiness checklist
        assert wizard.screen.__class__.__name__ == "HardwareScanScreen"
        cards = list(wizard.screen.query(HardwareBayCard))
        assert len(cards) == 2
        readiness_text = str(wizard.screen.query_one("#readiness-box", Static).render())
        assert "NVIDIA Driver" in readiness_text
        assert "Kernel P2P" in readiness_text

        # Step 1 -> Step 2 (Workspace + External Roots + optional HF_TOKEN)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "WorkspaceScreen"
        # Quick-scan hint detects existing local GGUF in external_model_roots
        assert "1 existing model" in str(wizard.screen.query_one("#ext-scan-hint", Static).render())
        # Inline validation blocks missing external model directory
        wizard.screen.query_one("#input-ext-roots", Input).value = str(tmp_path / "does_not_exist")
        await pilot.click("#btn-next")
        await pilot.pause(0.25)
        assert wizard.screen.__class__.__name__ == "WorkspaceScreen"
        assert "not found" in str(wizard.screen.query_one("#error-banner", Static).render())

        wizard.screen.query_one("#input-ext-roots", Input).value = str(ext_models)
        wizard.screen.query_one("#input-hf-token", Input).value = "hf_pilot_secret_token"

        # Step 2 -> Step 3 (Router & Engines)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "EnginesScreen"

        # Step 3 -> Step 4 (Redesigned Multi-Select Model Selection)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "StarterModelsScreen"
        assert "Local Models Detected: 1" in str(wizard.screen.query_one("#local-models-banner", Static).render())
        model_list = wizard.screen.query_one("#model-list", SelectionList)
        assert list(model_list.selected) == []
        # Toggle the first starter model via Space (multi-select)
        await pilot.press("space")
        await pilot.pause(0.05)
        selected_models = list(model_list.selected)
        assert len(selected_models) == 1
        picked_starter = str(selected_models[0])
        # No side effects (no downloads or disk writes) before Step 8 commit
        assert fake_hf.downloads == []
        assert not target_home.exists()

        # Step 4 -> Step 5 (Roles / Model Types)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "RolesScreen"
        # Back-nav check to Step 4 restores previously checked starter model
        await pilot.click("#btn-back")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "StarterModelsScreen"
        reloaded_models = wizard.screen.query_one("#model-list", SelectionList)
        assert picked_starter in list(reloaded_models.selected)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "RolesScreen"

        # Deselect a default role, advance, go back, and verify it remains in the SelectionList
        roles_list = wizard.screen.query_one("#roles-list", SelectionList)
        roles_list.deselect("coding")
        wizard.screen.query_one("#input-custom-roles", Input).value = "vision"

        # Step 5 -> Step 6 (Power Tuning & Linux bwrap Sandboxing)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "PowerSandboxScreen"
        await pilot.click("#btn-back")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "RolesScreen"
        reloaded_roles = wizard.screen.query_one("#roles-list", SelectionList)
        assert "coding" not in reloaded_roles.selected
        reloaded_roles.select("coding")
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "PowerSandboxScreen"

        # Progressive disclosure: enable power tuning first so #power-details is visible
        await pilot.click("#chk-power")
        await pilot.pause(0.05)
        # Inline validation blocks invalid PSU cap
        wizard.screen.query_one("#input-psu-cap", Input).value = "not-a-number"
        await pilot.click("#btn-next")
        await pilot.pause(0.25)
        assert wizard.screen.__class__.__name__ == "PowerSandboxScreen"
        assert "PSU cap" in str(wizard.screen.query_one("#error-banner", Static).render())

        wizard.screen.query_one("#input-psu-cap", Input).value = "650"
        wizard.screen.query_one("#chk-sandbox").scroll_visible(animate=False)
        await pilot.pause(0.05)
        await pilot.click("#chk-sandbox")
        await pilot.pause(0.05)

        # Step 6 -> Step 7 (Networking: Ports, LAN API, Tailscale)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "NetworkingScreen"
        # Inline validation blocks colliding ports
        wizard.screen.query_one("#input-daemon-port", Input).value = "8421"
        wizard.screen.query_one("#input-router-port", Input).value = "8421"
        await pilot.click("#btn-next")
        await pilot.pause(0.25)
        assert wizard.screen.__class__.__name__ == "NetworkingScreen"
        assert "different" in str(wizard.screen.query_one("#error-banner", Static).render())

        wizard.screen.query_one("#input-router-port", Input).value = "8081"
        await pilot.click("#chk-lan")
        wizard.screen.query_one("#input-lan-hosts", Input).value = "192.168.1.42"
        await pilot.click("#chk-tailscale")
        wizard.screen.query_one("#input-ts-host", Input).value = "myrig.tail123.ts.net"
        await pilot.pause(0.05)

        # Step 7 -> Step 8 (Review, Install Manifest, Progress Bar & Explicit Done/Exit)
        await pilot.click("#btn-next")
        await pilot.pause(0.05)
        assert wizard.screen.__class__.__name__ == "SmokeTestScreen"
        review_text = str(wizard.screen.query_one("#review-box", Static).render())
        assert picked_starter in review_text
        assert "Install Manifest" in review_text
        assert fake_hf.downloads == []  # Still no side effects before clicking Install & Initialize

        await pilot.click("#btn-finish")
        await pilot.pause(0.25)
        # Screen stays open on summary with progress bar at 100% until user clicks Done / Exit
        assert wizard.apply_summary is not None
        assert wizard.screen.query_one("#install-progress", ProgressBar).progress == 100
        assert wizard.screen.query_one("#btn-back", Button).disabled is True
        await pilot.click("#btn-done")
        await pilot.pause(0.1)

    summary = wizard.apply_summary
    assert summary is not None
    assert summary.gpu_count == 2
    assert summary.sandbox_profile == "linux_bwrap_offline"
    assert summary.starter_model_status == "downloaded"
    assert summary.starter_model_path is not None
    assert len(fake_hf.downloads) == 1
    assert summary.scanned_artifacts == 2  # 1 external GGUF + 1 downloaded starter GGUF
    assert summary.scanned_media_companions == 1
    assert summary.hf_token_saved is True
    assert "vision" in summary.api_role_ids
    assert "coding" in summary.api_role_ids
    assert summary.power_enabled is True
    assert summary.power_profile_names == ["Silent", "Balanced", "Max Perf"]
    assert summary.daemon_port == 8421
    assert summary.router_port == 8081
    assert summary.network_mode == "lan+tailscale"
    assert summary.tailscale_hostname == "myrig.tail123.ts.net"
    assert summary.generated_router_api_key is not None
    # CHASSIS_ADMIN_TOKEN is always ensured during setup (surfaced for LAN/Tailscale)
    assert summary.generated_admin_token is not None
    assert summary.generated_admin_token.startswith("chs_admin_")
    assert summary.doctor_results == {}  # run_smoke_test was False -> doctor() gated off

    ws = Workspace(target_home)
    store = ConfigStore(ws)
    saved_settings = store.load_settings()
    assert ws.hardware_json.is_file()
    assert ws.db_path.is_file()
    assert saved_settings.sandbox_default == "linux_bwrap_offline"
    assert saved_settings.selected_engines == summary.selected_engines
    assert saved_settings.power_enabled is True
    assert saved_settings.power_psu_cap_w == 650
    assert len(saved_settings.power_profiles) == 3
    assert saved_settings.power_profiles[0].limits_w  # Seeded from NVML GPU power bounds
    assert saved_settings.allowed_lan_hosts == ["192.168.1.42"]
    assert saved_settings.tailscale_hostname == "myrig.tail123.ts.net"
    assert SecretsStore(ws).get_secret("HF_TOKEN") == "hf_pilot_secret_token"
    assert SecretsStore(ws).get_secret("CHASSIS_ADMIN_TOKEN") == summary.generated_admin_token


@pytest.mark.asyncio
async def test_wizard_fit_meter_kv_scales_and_doctor_gated(tmp_path: Path) -> None:
    short_ctx = render_fit_meter(
        {"id": "a", "name": "Small", "estimated_weights_mib": 7400, "recommended_n_ctx": 32768},
        usable_vram_mib=24576,
        usable_ram_mib=32768,
    )
    long_ctx = render_fit_meter(
        {"id": "b", "name": "Large", "estimated_weights_mib": 22000, "recommended_n_ctx": 131072},
        usable_vram_mib=32768,
        usable_ram_mib=32768,
    )
    assert "32K ctx" in short_ctx
    assert "128K ctx" in long_ctx
    assert short_ctx != long_ctx

    # When run_smoke_test is False, doctor() must not run even when a local binary is provided
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    summary = await apply_wizard_config(
        WizardConfig(
            chassis_home=str(tmp_path / "gated-home"),
            selected_engines=["llama.cpp:baseline"],
            local_binaries={"llama.cpp:baseline": str(fake_bin)},
            run_smoke_test=False,
        ),
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=True),
    )
    assert summary.doctor_results == {}
    assert summary.smoke_status == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_prefix"),
    [
        ({"lan_enabled": True, "enable_admin_token": True}, "chs_admin_"),
        ({"lan_enabled": True, "custom_admin_token": "my-custom-admin"}, "my-custom-admin"),
    ],
)
async def test_admin_token_opt_in_persists_when_enabled(tmp_path: Path, kwargs: dict, expected_prefix: str) -> None:
    summary = await apply_wizard_config(
        WizardConfig(chassis_home=str(tmp_path / "home"), selected_engines=[], download_models_now=False, **kwargs),
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=True),
    )
    assert summary.generated_admin_token is not None
    assert summary.generated_admin_token.startswith(expected_prefix)
    assert SecretsStore(Workspace(tmp_path / "home")).get_secret("CHASSIS_ADMIN_TOKEN") == summary.generated_admin_token


@pytest.mark.asyncio
async def test_admin_token_always_generated_on_lan(tmp_path: Path) -> None:
    summary = await apply_wizard_config(
        WizardConfig(
            chassis_home=str(tmp_path / "home"),
            selected_engines=[],
            download_models_now=False,
            lan_enabled=True,
        ),
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=True),
    )
    assert summary.generated_admin_token is not None
    assert summary.generated_admin_token.startswith("chs_admin_")
    assert SecretsStore(Workspace(tmp_path / "home")).get_secret("CHASSIS_ADMIN_TOKEN") == summary.generated_admin_token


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
                "power_enabled": True,
                "power_psu_cap_w": 750,
                "network_mode": "tailscale",
                "tailscale_hostname": "workstation.tail99.ts.net",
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
    assert data["tailscale_hostname"] == "workstation.tail99.ts.net"
    assert data["power_enabled"] is True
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
        WizardConfig(chassis_home=str(target_home), network_mode="localhost", power_enabled=True),
        nvml_backend=nvml,
    )
    assert summary.gpu_count == 2
    assert "Chassis Setup (Plain Mode)" in text
    assert "AUTO-GATED FALLBACK" in text
    assert "API Roles: chatting, coding" in text
    assert "Power tuning: enabled" in text
    assert "\x1b[" not in text  # Zero ANSI escapes in plain mode


def test_readiness_checklist_surfaces_kernel_p2p_and_rebar_links() -> None:
    nvml = make_heterogeneous_dual_nvml(p2p_ok=False)
    hw = probe_hardware(nvml_backend=nvml)
    # Force ReBAR disabled on GPU0 to verify BIOS guide link appears alongside P2P unlock link
    hw.gpus[0].rebar_enabled = False
    checklist = render_readiness_checklist(hw)
    assert KERNEL_P2P_UNLOCK_URL in checklist
    assert REBAR_GUIDE_URL in checklist
    assert "LOCKED" in checklist
    assert "DISABLED" in checklist
