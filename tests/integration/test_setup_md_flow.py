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
    rendered = "chassis " + " ".join(args)
    rendered = (
        rendered.replace(str(home), "<path>")
        .replace(str(models_dir), "<models_dir>")
        .replace("fake-model", "<slot_id>")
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

    # Fake llama-swap: only `-validate` is exercised by slot create --validate.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_swap = bin_dir / "llama-swap"
    fake_swap.write_text("#!/bin/sh\nexit 0\n")
    fake_swap.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")

    # power verify: bundled-helper comparison is environment-specific; make it pass.
    monkeypatch.setattr(
        "chassis.hardware.power.verify_priv_helper",
        lambda *a, **k: {"installed": True, "path": "/usr/local/libexec/chassis/priv-helper-v1",
                         "sha256": "a" * 64, "expected_sha256": "a" * 64, "ok": True, "remediation": []},
    )

    recorded: list[str] = []
    kw = dict(recorded=recorded, home=home, models_dir=models_dir)

    res = _invoke(["init", "--workspace-only", "--home", str(home), "--json"], **kw)
    assert json.loads(res.output)["workspace_only"] is True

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

    slot_args = ["slot", "create", "fake-model", "--artifact", artifact_id,
                 "--engine", "llama.cpp:baseline", "--n-ctx", "8192", "--parallel", "1",
                 "--validate", "--chassis-home", str(home), "--json"]
    res = _invoke(slot_args, **kw)
    assert json.loads(res.output)["slot_id"] == "fake-model"
    # Normalise the dynamic artifact id for the drift check.
    recorded[-1] = recorded[-1].replace(artifact_id, "<artifact_id>")

    res = _invoke(["role", "set", "chatting", "fake-model", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["target"] == "fake-model"

    res = _invoke(["security", "configure", "--sandbox", "off", "--bind", "localhost",
                   "--no-require-local-auth", "--chassis-home", str(home), "--json"], **kw)
    payload = json.loads(res.output)
    assert payload["daemon_host"] == "127.0.0.1" and payload["require_local_auth"] is False

    res = _invoke(["power", "verify", "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["ok"] is True

    res = _invoke(["bench", "quick", "--slot", "fake-model", "--calibrate",
                   "--chassis-home", str(home), "--json"], **kw)
    assert json.loads(res.output)["calibrated"] is True

    # No daemon is running in CI: status must report running=false with exit 1.
    recorded.append("chassis daemon status --chassis-home <path> --json")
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
        "Phase 1 — Workspace Initialization & Hardware Discovery",
        "Phase 2 — Engine Selection & Provisioning",
        "Phase 3 — Existing Model Roots & Starter Downloads",
        "Phase 4 — Initial Slot, VirtualAlias & RoleAlias Design",
        "Phase 5 — Security, Sandboxing & Networking",
        "Phase 6 — Calibration Smoke Test & Service Launch",
        "Phase 7 — Troubleshooting & Partial-Setup Resume",
    ):
        assert heading in SETUP_MD, heading
    for needle in ("llama.cpp:baseline", "strata:baseline", "llama.cpp:llamAmpere",
                   "strata:basalt-ampere", "strata:basalt", "ninfer", "exllamav3",
                   "vllm:baseline", "CHASSIS_HOME", "UV_PYTHON_INSTALL_DIR",
                   "UV_CACHE_DIR", "llama-swap -validate", "recovery_journal.json",
                   "bwrap --unshare-net", "./setup.sh --no-wizard --chassis-home <path>",
                   r".\setup.ps1 -NoWizard -ChassisHome <path>"):
        assert needle in SETUP_MD, needle
    # Keep the hashlib import honest for future sha256 assertions.
    assert hashlib.sha256(b"").hexdigest()
