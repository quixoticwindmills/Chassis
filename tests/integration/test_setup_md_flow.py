"""Phase 4 gate: execute the exact `--json` sequence documented in setup.md.

Uses Typer CliRunner with a FakeNVML-backed hardware probe, a fake GGUF
artifact, and a fake `llama-swap` binary on PATH. Asserts every invoked
command (path-normalised) appears verbatim in setup.md so the playbook
cannot drift from the real CLI.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chassis.cli.main import app
from chassis.hardware.probe import probe_hardware
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

runner = CliRunner()
ROOT = Path(__file__).parents[2]
SETUP_MD = (ROOT / "setup.md").read_text(encoding="utf-8")


def _invoke(args: list[str], *, recorded: list[str], home: Path, models_dir: Path) -> object:
    res = runner.invoke(app, args)
    rendered = "./chassis " + " ".join(args)
    rendered = (
        rendered.replace(str(home), "<path>")
        .replace(str(models_dir), "<models_dir>")
        .replace("fake-model", "<config_id>")
    )
    recorded.append(rendered)
    assert res.exit_code == 0, f"{rendered}\nexit={res.exit_code}\n{res.output}"
    return res


def test_setup_md_flow_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "chassis-home"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    write_synthetic_gguf(
        models_dir / "fake-model-Q4_K_M.gguf",
        {"general.architecture": "qwen2", "general.name": "Fake Model"},
    )

    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    # Provision a confined fake llama-swap in upstream.lock.json (never relying on PATH fallback).
    from chassis.core.config_store import ConfigStore
    from chassis.core.models import ComponentLock, ComponentVersion
    from chassis.core.workspace import Workspace

    recorded: list[str] = []
    kw = dict(recorded=recorded, home=home, models_dir=models_dir)

    res = _invoke(["init", "--workspace-only", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["workspace_only"] is True

    # Stage confined fake llama-swap into data/bin/pkg/llama-swap/v286/llama-swap
    ws = Workspace(home)
    pkg_dir = ws.bin_pkg_dir / "llama-swap" / "v286"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    fake_swap = pkg_dir / "llama-swap"
    fake_swap.write_text("#!/bin/sh\nexit 0\n")
    fake_swap.chmod(0o755)
    store = ConfigStore(ws)
    lock = store.load_upstream_lock()
    lock.components["llama-swap"] = ComponentLock(
        active_version="v286",
        versions={
            "v286": ComponentVersion(
                platform="linux-amd64",
                asset="llama-swap-v286.tar.gz",
                url="https://example.invalid/llama-swap-v286.tar.gz",
                sha256="a" * 64,
                install_dir="data/bin/pkg/llama-swap/v286",
                binary_relpath="llama-swap",
            )
        },
    )
    store.save_upstream_lock(lock)

    res = _invoke(["info", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["chassis_home"] == str(home.resolve())

    res = _invoke(["doctor", "env", "--chassis-home", str(home), "--json"], **kw)
    assert "clean_room_ready" in json.loads(res.output)

    res = _invoke(["hardware", "probe", "--save", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["gpus"][0]["name"] == "NVIDIA GeForce RTX 3090"
    assert (home / "config" / "hardware.json").exists()

    res = _invoke(["engine", "catalog", "--match-hardware", "--chassis-home", str(home), "--json"], **kw)
    ids = {row["id"] for row in json.loads(res.output)}
    assert "llama.cpp:baseline" in ids

    res = _invoke(["library", "roots", "add", str(models_dir), "--chassis-home", str(home), "--json"], **kw)
    assert str(models_dir.resolve()) in json.loads(res.output)["roots"]

    res = _invoke(["library", "scan", "--chassis-home", str(home), "--json"], **kw)
    artifacts = json.loads(res.output)
    assert artifacts, res.output
    artifact_id = artifacts[0]["artifact_id"]

    res = _invoke(["library", "starters", "--fit", "--chassis-home", str(home), "--json"], **kw)
    assert isinstance(json.loads(res.output), list)

    slot_args = ["config", "create", "fake-model", "--artifact", artifact_id,
                 "--engine", "llama.cpp:baseline", "--n-ctx", "8192", "--parallel", "1",
                 "--validate", "--chassis-home", str(home), "--json"]
    res = _invoke(slot_args, **kw)
    assert json.loads(res.output)["config_id"] == "fake-model"
    # Normalise the dynamic artifact id for the drift check.
    recorded[-1] = recorded[-1].replace(artifact_id, "<artifact_id>")

    res = _invoke(["role", "set", "chatting", "fake-model", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["config_id"] == "fake-model"

    res = _invoke(["security", "configure", "--sandbox", "off", "--bind", "localhost",
                   "--no-require-local-auth", "--chassis-home", str(home), "--json"], **kw)
    payload = json.loads(res.output)
    assert payload["daemon_host"] == "127.0.0.1" and payload["require_local_auth"] is False

    # power verify: bundled-helper comparison is environment-specific; make it pass.
    monkeypatch.setattr(
        "chassis.hardware.power.verify_priv_helper",
        lambda *a, **k: {"installed": True, "path": "/usr/local/libexec/chassis/priv-helper-v1",
                         "sha256": "a" * 64, "expected_sha256": "a" * 64, "ok": True, "remediation": []},
    )

    res = _invoke(["power", "verify", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["ok"] is True

    res = _invoke(["bench", "quick", "--config", "fake-model", "--calibrate",
                   "--chassis-home", str(home), "--json"], **kw)
    bench_out = json.loads(res.output)
    assert bench_out["status"] == "analytical_only"
    assert bench_out["analytical_fallback"] is True

    # No daemon is running in CI: status must report running=false with exit 1.
    recorded.append("./chassis daemon status --chassis-home <path> --json")
    res = runner.invoke(app, ["daemon", "status", "--chassis-home", str(home), "--json"])
    assert res.exit_code == 1
    assert json.loads(res.output)["running"] is False

    # Drift gate: every invoked command appears verbatim in setup.md.
    for cmd in recorded:
        assert cmd in SETUP_MD, f"setup.md is missing: {cmd}"


def test_setup_md_required_sections() -> None:
    for heading in (
        "Purpose & When to Use", "Agent Operating Rules",
        "Phase 0 — Environment & Repo Bootstrap",
        "Phase 0.5 — Toolchain Audit",
        "Phase 1 — Workspace Initialization & Hardware Discovery",
        "1.1 GPUs & driver", "1.2 Kernel unlock", "1.3 ReBAR per GPU",
        "1.4 P2P links", "1.5 Persistence mode & memlock",
        "1.6 cuBLAS 13 / glibc / AVX2 decision", "1.7 Power-limiting decision",
        "1.8 Headroom/reserve defaults",
        "Phase 2 — Engine Selection & Provisioning",
        "Phase 3 — Existing Model Roots & Starter Downloads",
        "Phase 4 — Initial Config, Companion Files, Tags & API Role Design",
        "Phase 5 — Security, Sandboxing & Networking",
        "Phase 6 — Calibration Smoke Test & Service Launch",
        "Phase 7 — Troubleshooting & Partial-Setup Resume",
    ):
        assert heading in SETUP_MD, heading
    for needle in ("command -v", "--version", "install", "defer", "winget install astral-sh.uv",
                   "hard stop", "hardware probe --save", "power enable", "patchelf", "nvidia-smi",
                   "--display-headroom-mib", "--tailscale-hostname", "--allowed-lan-host"):
        assert needle in SETUP_MD, needle
    for needle in ("llama.cpp:baseline", "strata:baseline", "llama.cpp:llamAmpere",
                   "llama.cpp:glimmer-turbo", "strata:basalt-ampere", "strata:basalt",
                   "ninfer:official", "ninfer:community", "exllamav3:tabbyapi",
                   "vllm:baseline", "CHASSIS_HOME", "UV_PYTHON_INSTALL_DIR",
                   "UV_CACHE_DIR", "llama-swap -validate", "recovery_journal.json",
                   "bwrap --unshare-net", "./setup.sh --no-wizard --chassis-home <path>",
                   r".\setup.ps1 -NoWizard -ChassisHome <path>"):
        assert needle in SETUP_MD, needle
    # Chassis targets Linux + NVIDIA and Windows + NVIDIA only (no macOS brew paths).
    assert "brew install" not in SETUP_MD
    # Keep the hashlib import honest for future sha256 assertions.
    assert hashlib.sha256(b"").hexdigest()


def test_hardware_probe_headroom_and_security_configure_network_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chassis.core.config_store import ConfigStore
    from chassis.core.workspace import Workspace

    home = tmp_path / "chassis-home"
    monkeypatch.setattr(
        "chassis.cli.main.probe_hardware",
        lambda settings=None, **kw: probe_hardware(settings, nvml_backend=make_single_3090_nvml()),
    )

    res_hw = runner.invoke(
        app,
        [
            "hardware",
            "probe",
            "--save",
            "--display-headroom-mib",
            "1536",
            "--headless-headroom-mib",
            "512",
            "--host-ram-reserve-mib",
            "6144",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert res_hw.exit_code == 0, res_hw.output
    saved_settings = ConfigStore(Workspace(home)).load_settings()
    assert saved_settings.display_gpu_headroom_mib == 1536
    assert saved_settings.headless_gpu_headroom_mib == 512
    assert saved_settings.host_ram_reserve_mib == 6144

    res_lan = runner.invoke(
        app,
        [
            "security",
            "configure",
            "--bind",
            "lan",
            "--require-remote-auth",
            "--allowed-lan-host",
            "192.168.1.50",
            "--allowed-lan-host",
            "rig.local",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert res_lan.exit_code == 0, res_lan.output
    lan_payload = json.loads(res_lan.output)
    assert lan_payload["lan_enabled"] is True
    assert lan_payload["require_remote_auth"] is True
    assert lan_payload["allowed_lan_hosts"] == ["192.168.1.50", "rig.local"]

    res_ts = runner.invoke(
        app,
        [
            "security",
            "configure",
            "--bind",
            "tailscale",
            "--tailscale-hostname",
            "my-rig.tail1234.ts.net",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert res_ts.exit_code == 0, res_ts.output
    ts_payload = json.loads(res_ts.output)
    assert ts_payload["tailscale_enabled"] is True
    assert ts_payload["tailscale_hostname"] == "my-rig.tail1234.ts.net"
    assert len(ts_payload["tailscale_serve_commands"]) == 2
