import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from chassis.cli.main import app
from chassis.core.workspace import Workspace
from chassis.daemon.pidfile import read_pidfile, status_dict, write_pidfile

runner = CliRunner()


def test_init_workspace_only_idempotent(tmp_path: Path) -> None:
    home = tmp_path / "home"
    for _ in range(2):
        res = runner.invoke(app, ["init", "--workspace-only", "--home", str(home), "--json"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["has_admin_token"]
    secrets_text = (home / "config" / "secrets.env").read_text()
    assert secrets_text.count("CHASSIS_ROUTER_ADMIN_TOKEN") == 1
    assert secrets_text.count("CHASSIS_ADMIN_TOKEN") == 1
    assert "CHASSIS_DAEMON_TOKEN" not in secrets_text
    assert (home / "config" / "auth.yaml").exists()


def test_daemon_pidfile_and_status(tmp_path: Path) -> None:
    proc = subprocess.Popen(["sleep", "30"])
    try:
        rec = write_pidfile(Workspace(tmp_path), pid=proc.pid, host="127.0.0.1", port=8420)
        assert read_pidfile(Workspace(tmp_path)).pid == proc.pid
        assert rec.process_start_time is not None
        assert status_dict(Workspace(tmp_path))["running"] is True
        res = runner.invoke(app, ["daemon", "stop", "--json", "--chassis-home", str(tmp_path)])
        assert res.exit_code == 0 and json.loads(res.output)["stopped"]
        assert proc.wait(timeout=5) == -15
    finally:
        if proc.poll() is None:
            proc.kill()


def test_config_role_security_bench(tmp_path: Path) -> None:
    runner.invoke(app, ["init", "--workspace-only", "--home", str(tmp_path), "--json"])
    res = runner.invoke(app, ["config", "create", "s1", "--artifact", "a1", "--json", "--chassis-home", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "config" / "configs.d" / "s1.yaml").exists()
    res = runner.invoke(app, ["role", "set", "chatting", "s1", "--json", "--chassis-home", str(tmp_path)])
    assert res.exit_code == 0 and json.loads(res.output)["config_id"] == "s1"
    res = runner.invoke(app, ["security", "configure", "--sandbox", "on", "--bind", "localhost", "--json", "--chassis-home", str(tmp_path)])
    assert res.exit_code == 0 and json.loads(res.output)["sandbox"] == "linux_bwrap_offline"
    res = runner.invoke(app, ["bench", "quick", "--config", "s1", "--calibrate", "--json", "--chassis-home", str(tmp_path)])
    bench_payload = json.loads(res.output)
    assert res.exit_code == 0
    assert bench_payload["status"] == "analytical_only"
    assert bench_payload["analytical_fallback"] is True
    assert bench_payload["calibrated"] is False


def test_scripts_posix() -> None:
    root = Path(__file__).parents[2]
    setup_sh = (root / "setup.sh").read_text(encoding="utf-8")
    assert setup_sh.startswith("#!/bin/sh")
    assert "pgrep" not in setup_sh
    assert "mapfile" not in setup_sh
    assert "--chassis-home" in setup_sh
    assert "start.sh" in setup_sh
    # start.sh must only be written after `init` completes
    assert setup_sh.index("init --") < setup_sh.index('cat > "$ROOT_DIR/start.sh"')

    setup_ps1 = (root / "setup.ps1").read_text(encoding="utf-8")
    assert "start.ps1" in setup_ps1
    assert setup_ps1.index("init --") < setup_ps1.index('Join-Path $RootDir "start.ps1"')

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert "/start.sh" in gitignore and "/start.ps1" in gitignore
