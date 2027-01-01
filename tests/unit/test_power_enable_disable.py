from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chassis.cli.main import app
from chassis.core.config_store import ConfigStore
from chassis.core.models import GpuInfo, HardwareProfile, HostMemoryInfo
from chassis.core.workspace import Workspace
from chassis.hardware.power import verify_priv_helper

runner = CliRunner()


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="595.112.07",
        cuda_version="13.2",
        gpus=[
            GpuInfo(index=0, pool="gpu0", name="GPU 0", gpu_uuid="GPU-0", pci_bus_id="0000:09:00.0",
                    sm_major=8, sm_minor=6, sm_arch="sm_86", vram_total_mib=24576, vram_usable_mib=23552,
                    power_min_w=100.0, power_max_w=320.0, power_default_w=350.0),
            GpuInfo(index=1, pool="gpu1", name="GPU 1", gpu_uuid="GPU-1", pci_bus_id="0000:0a:00.0",
                    sm_major=8, sm_minor=6, sm_arch="sm_86", vram_total_mib=24576, vram_usable_mib=24320,
                    power_min_w=50.0, power_max_w=400.0, power_default_w=300.0),
        ],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=65536, ram_available_mib=32768),
    )


def _workspace(tmp_path: Path, *, save_hw: bool = True) -> Workspace:
    ws = Workspace(tmp_path)
    ws.ensure_layout()
    if save_hw:
        ConfigStore(ws).save_hardware(_hw())
    return ws


def test_power_enable_fallback_seeds_and_clamps_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    monkeypatch.setattr("chassis.cli.main._try_daemon_request", lambda *a, **k: (False, 0, None))
    res = runner.invoke(app, ["power", "enable", "--psu-cap", "700", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["power_enabled"] is True and payload["power_psu_cap_w"] == 700
    assert payload["source"] == "local"
    by_id = {p["id"]: p["limits_w"] for p in payload["power_profiles"]}
    assert by_id["silent"]["0000:09:00.0"] == 228  # 65% of 350
    assert by_id["balanced"]["0000:09:00.0"] == 280  # 80% of 350
    assert by_id["max_perf"]["0000:09:00.0"] == 320  # 100% of 350 clamped to NVML max
    assert by_id["silent"]["0000:0a:00.0"] == 195
    saved = ConfigStore(ws).load_settings()
    assert saved.power_enabled is True and saved.power_psu_cap_w == 700
    assert saved.power_profiles[2].limits_w["0000:09:00.0"] == 320


def test_power_enable_daemon_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    calls: list[tuple] = []

    def fake_daemon(ws_arg, method, path, **kw):
        calls.append((method, path, kw.get("json_body")))
        if method == "GET" and path == "/api/v1/system/status":
            return True, 200, {"chassis_home": str(ws.root.resolve()), "power_enabled": False}
        if method == "GET" and path == "/api/v1/settings":
            return True, 200, ConfigStore(ws).load_settings().model_dump(mode="json")
        return True, 200, {"power_enabled": True}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_daemon)
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["source"] == "daemon"
    assert [(c[0], c[1]) for c in calls] == [
        ("GET", "/api/v1/system/status"),
        ("GET", "/api/v1/settings"),
        ("PUT", "/api/v1/settings"),
    ]
    assert calls[2][2]["power_enabled"] is True
    assert calls[2][2]["power_profiles"][0]["limits_w"]["0000:09:00.0"] == 228
    assert not ws.settings_json.exists()  # daemon owns persistence


def test_power_enable_daemon_foreign_workspace_identical_defaults_falls_back_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path / "ws-a")
    foreign = tmp_path / "ws-b"
    foreign.mkdir()
    calls: list[tuple] = []

    def fake_daemon(ws_arg, method, path, **kw):
        calls.append((method, path))
        if method == "GET" and path == "/api/v1/system/status":
            return True, 200, {"chassis_home": str(foreign.resolve()), "power_enabled": False}
        return True, 200, ConfigStore(ws).load_settings().model_dump(mode="json")

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_daemon)
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(ws.root), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source"] == "local" and payload["daemon_skipped"]
    assert calls == [("GET", "/api/v1/system/status")]  # never GET/PUT settings on foreign daemon
    assert ConfigStore(ws).load_settings().power_enabled is True


def test_power_enable_daemon_settings_mismatch_falls_back_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    calls: list[tuple] = []

    def fake_daemon(ws_arg, method, path, **kw):
        calls.append((method, path))
        if method == "GET" and path == "/api/v1/system/status":
            # Legacy daemon without chassis_home in /api/v1/system/status
            return True, 200, {"power_enabled": False}
        if method == "GET" and path == "/api/v1/settings":
            other = ConfigStore(ws).load_settings().model_dump(mode="json")
            other["ui_theme"] = "tokyo-night"  # different workspace's daemon
            other["daemon_host"] = "0.0.0.0"
            return True, 200, other
        return True, 200, {}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_daemon)
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source"] == "local" and payload["daemon_skipped"]
    assert [c[0] for c in calls] == ["GET", "GET"]  # never PUT to the foreign daemon
    assert ConfigStore(ws).load_settings().power_enabled is True


def test_power_enable_daemon_error_does_not_fall_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    monkeypatch.setattr("chassis.cli.main._try_daemon_request", lambda *a, **k: (True, 500, {"detail": "nope"}))
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 1
    assert not ws.settings_json.exists()


def test_power_enable_probes_when_no_saved_hardware(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _workspace(tmp_path, save_hw=False)
    monkeypatch.setattr("chassis.cli.main._try_daemon_request", lambda *a, **k: (False, 0, None))
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: _hw())
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["power_profiles"][1]["limits_w"]["0000:0a:00.0"] == 240


def test_power_disable_and_reenable_preserves_custom_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    monkeypatch.setattr("chassis.cli.main._try_daemon_request", lambda *a, **k: (False, 0, None))
    assert runner.invoke(app, ["power", "enable", "--psu-cap", "700", "--chassis-home", str(tmp_path), "--json"]).exit_code == 0

    # Customize the silent profile wattage
    store = ConfigStore(ws)
    s = store.load_settings()
    s.power_profiles[0].limits_w["0000:09:00.0"] = 210
    store.save_settings(s)

    res = runner.invoke(app, ["power", "disable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["power_enabled"] is False and payload["power_psu_cap_w"] is None
    assert payload["power_profiles"][0]["limits_w"] == {"0000:09:00.0": 210, "0000:0a:00.0": 195}
    assert store.load_settings().power_enabled is False

    # Re-enabling keeps the customized profile intact
    res_on = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res_on.exit_code == 0, res_on.output
    assert json.loads(res_on.output)["power_profiles"][0]["limits_w"]["0000:09:00.0"] == 210
    assert store.load_settings().power_profiles[0].limits_w["0000:09:00.0"] == 210

    # Explicit --reset-profiles re-seeds defaults from hardware bounds
    res_reset = runner.invoke(
        app, ["power", "enable", "--reset-profiles", "--chassis-home", str(tmp_path), "--json"]
    )
    assert res_reset.exit_code == 0, res_reset.output
    assert json.loads(res_reset.output)["power_profiles"][0]["limits_w"]["0000:09:00.0"] == 228


@pytest.mark.parametrize("platform_name", ["win32", "darwin"])
@pytest.mark.parametrize("argv", [["power", "enable"], ["power", "disable"]])
def test_power_enable_disable_refuse_on_non_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str, argv: list[str]
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    res = runner.invoke(app, [*argv, "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code != 0
    assert "Linux" in res.output
    assert not (tmp_path / "config" / "settings.json").exists()


def test_verify_priv_helper_remediation_is_portable() -> None:
    report = verify_priv_helper(Path("/usr/local/libexec/chassis/priv-helper-v1"), expected_sha256="0" * 64)
    assert report["ok"] is False
    assert all("<(" not in step for step in report["remediation"])
    assert all("/tmp/chassis-sudoers" not in step for step in report["remediation"])
    assert any("sudo install -m 0755" in step for step in report["remediation"])
    assert any("/scripts/chassis-priv-helper" in step for step in report["remediation"])
    assert all("sudo cp src/chassis" not in step and not step.startswith("src/") for step in report["remediation"])
    assert any("mktemp" in step and "sudo visudo -cf" in step and "sudo install -m 0440" in step for step in report["remediation"])


def test_power_disable_daemon_first_preserves_daemon_profiles_and_clears_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path)
    daemon_settings = ConfigStore(ws).load_settings().model_dump(mode="json")
    daemon_settings["power_enabled"] = True
    daemon_settings["power_psu_cap_w"] = 700
    daemon_settings["active_power_profile"] = "silent"
    daemon_settings["power_profiles"][0]["limits_w"] = {"0000:09:00.0": 205, "0000:0a:00.0": 190}
    calls: list[tuple] = []

    def fake_daemon(ws_arg, method, path, **kw):
        calls.append((method, path, kw.get("json_body")))
        if method == "GET" and path == "/api/v1/system/status":
            return True, 200, {"chassis_home": str(ws.root.resolve()), "power_enabled": True}
        if method == "GET" and path == "/api/v1/settings":
            return True, 200, daemon_settings
        return True, 200, kw.get("json_body")

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_daemon)
    res = runner.invoke(app, ["power", "disable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source"] == "daemon"
    assert payload["power_enabled"] is False
    assert payload["power_profiles"][0]["limits_w"] == {"0000:09:00.0": 205, "0000:0a:00.0": 190}
    put_body = calls[2][2]
    assert put_body["power_profiles"][0]["limits_w"] == {"0000:09:00.0": 205, "0000:0a:00.0": 190}
    assert put_body["active_power_profile"] is None


def test_apply_settings_change_uses_resolve_default_helper_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chassis.hardware.power as power_mod
    from chassis.core.models import SettingsConfig
    from chassis.daemon.app import DaemonState
    from chassis.hardware.power import LinuxSudoersPowerController
    from tests.fakes.fake_nvml import FakeNVML

    legacy_helper = tmp_path / "chassis-priv-helper"
    legacy_helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setattr(power_mod, "DEFAULT_LINUX_HELPER_PATH", tmp_path / "missing-v1")
    monkeypatch.setattr(power_mod, "LEGACY_LINUX_HELPER_PATH", legacy_helper)

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    state = DaemonState(workspace=ws, nvml_backend=FakeNVML([]))
    old_s = SettingsConfig(power_enabled=False)
    new_s = SettingsConfig(power_enabled=True, power_psu_cap_w=650)
    state.apply_settings_change(old_s, new_s)
    assert isinstance(state.power_controller, LinuxSudoersPowerController)
    assert state.power_controller.helper_path == legacy_helper
