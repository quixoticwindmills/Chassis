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
        if method == "GET":
            return True, 200, ConfigStore(ws).load_settings().model_dump(mode="json")
        return True, 200, {"power_enabled": True}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_daemon)
    res = runner.invoke(app, ["power", "enable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["source"] == "daemon"
    assert calls[0][0] == "GET" and calls[0][1] == "/api/v1/settings"
    assert calls[1][0] == "PUT" and calls[1][1] == "/api/v1/settings"
    assert calls[1][2]["power_enabled"] is True
    assert calls[1][2]["power_profiles"][0]["limits_w"]["0000:09:00.0"] == 228
    assert not ws.settings_json.exists()  # daemon owns persistence


def test_power_enable_daemon_settings_mismatch_falls_back_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    calls: list[tuple] = []

    def fake_daemon(ws_arg, method, path, **kw):
        calls.append((method, path))
        if method == "GET":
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
    assert [c[0] for c in calls] == ["GET"]  # never PUT to the foreign daemon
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


def test_power_disable_clears_cap_and_keeps_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    monkeypatch.setattr("chassis.cli.main._try_daemon_request", lambda *a, **k: (False, 0, None))
    assert runner.invoke(app, ["power", "enable", "--psu-cap", "700", "--chassis-home", str(tmp_path), "--json"]).exit_code == 0
    res = runner.invoke(app, ["power", "disable", "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["power_enabled"] is False and payload["power_psu_cap_w"] is None
    assert payload["power_profiles"][0]["limits_w"] == {"0000:09:00.0": 228, "0000:0a:00.0": 195}
    assert ConfigStore(ws).load_settings().power_enabled is False


@pytest.mark.parametrize("argv", [["power", "enable"], ["power", "disable"]])
def test_power_enable_disable_refuse_on_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    res = runner.invoke(app, [*argv, "--chassis-home", str(tmp_path), "--json"])
    assert res.exit_code != 0
    assert "Linux" in res.output
    assert not (tmp_path / "config" / "settings.json").exists()


def test_verify_priv_helper_remediation_is_portable() -> None:
    report = verify_priv_helper(Path("/usr/local/libexec/chassis/priv-helper-v1"), expected_sha256="0" * 64)
    assert report["ok"] is False
    assert all("<(" not in step for step in report["remediation"])
    assert any("sudo install -m 0755" in step for step in report["remediation"])
    assert any("/scripts/chassis-priv-helper" in step for step in report["remediation"])
    assert all("sudo cp src/chassis" not in step and not step.startswith("src/") for step in report["remediation"])
    assert any("sudo install -m 0440" in step for step in report["remediation"])
