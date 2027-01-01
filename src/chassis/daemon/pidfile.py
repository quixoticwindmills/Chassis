"""Daemon PID supervision: $CHASSIS_HOME/data/run/daemon.pid."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json
from chassis.core.models import utc_now_iso
from chassis.core.proc import get_process_start_time, is_pid_alive
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace


@dataclass
class DaemonPidRecord:
    pid: int
    started_at: str
    host: str
    port: int
    process_start_time: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pid_file_path(workspace: Workspace) -> Path:
    return workspace.run_dir / "daemon.pid"


def write_pidfile(workspace: Workspace, *, pid: int | None = None, host: str = "127.0.0.1", port: int = 8420) -> DaemonPidRecord:
    workspace.ensure_layout()
    pid = os.getpid() if pid is None else pid
    record = DaemonPidRecord(pid=pid, started_at=utc_now_iso(), host=host, port=port, process_start_time=get_process_start_time(pid))
    atomic_write_json(pid_file_path(workspace), record.to_dict())
    return record


def read_pidfile(workspace: Workspace) -> DaemonPidRecord | None:
    path = pid_file_path(workspace)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        return None
    try:
        return DaemonPidRecord(
            pid=int(data["pid"]),
            started_at=str(data.get("started_at") or ""),
            host=str(data.get("host") or "127.0.0.1"),
            port=int(data.get("port") or 8420),
            process_start_time=float(data["process_start_time"]) if isinstance(data.get("process_start_time"), (int, float)) else None,
        )
    except Exception:
        return None


def clear_pidfile(workspace: Workspace) -> None:
    pid_file_path(workspace).unlink(missing_ok=True)


def is_record_alive(record: DaemonPidRecord | None) -> bool:
    if record is None or record.pid <= 0:
        return False
    return is_pid_alive(record.pid, expected_start_time=record.process_start_time)


def health_check(
    host: str,
    port: int,
    *,
    timeout: float = 2.0,
    path: str = "/api/v1/system/health",
    token: str | None = None,
) -> bool:
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", "[::]", ""} else host
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for p in (path, "/api/v1/health"):
        try:
            req = urllib.request.Request(f"http://{connect_host}:{port}{p}", headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            continue
    return False


def wait_for_health(host: str, port: int, *, timeout_s: float = 10.0, token: str | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if health_check(host, port, timeout=1.0, token=token):
            return True
        time.sleep(0.1)
    return health_check(host, port, timeout=1.0, token=token)


def daemon_log_path(workspace: Workspace) -> Path:
    return workspace.logs_dir / "daemon.log"


def status_dict(workspace: Workspace) -> dict[str, Any]:
    record = read_pidfile(workspace)
    alive = is_record_alive(record)
    token = SecretsStore(workspace).get_admin_token() if alive else None
    healthy = health_check(record.host, record.port, timeout=0.75, token=token) if alive and record else False
    return {
        "running": bool(alive),
        "healthy": bool(healthy),
        "pid": record.pid if record else None,
        "started_at": record.started_at if record else None,
        "host": record.host if record else None,
        "port": record.port if record else None,
        "process_start_time": record.process_start_time if record else None,
        "pid_file": str(pid_file_path(workspace)),
        "log_file": str(daemon_log_path(workspace)),
    }


def _terminate(pid: int, sig: int) -> None:
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)
    else:
        try:
            import psutil
            if sig == signal.SIGTERM:
                psutil.Process(pid).terminate()
            else:
                psutil.Process(pid).kill()
        except Exception:
            pass


def stop_record(workspace: Workspace, *, grace_s: float = 10.0) -> dict[str, Any]:
    record = read_pidfile(workspace)
    if record is None:
        return {"running": False, "stopped": False, "pid": None}
    token = SecretsStore(workspace).get_admin_token() if is_record_alive(record) else None
    healthy = health_check(record.host, record.port, timeout=0.75, token=token) if is_record_alive(record) else False
    if not is_record_alive(record):
        clear_pidfile(workspace)
        return {"running": False, "stopped": False, "pid": record.pid, "healthy": healthy, "stale": True}
    pid = record.pid
    _terminate(pid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.2, grace_s)
    while time.monotonic() < deadline:
        if not is_pid_alive(pid, expected_start_time=record.process_start_time):
            break
        time.sleep(0.05)
    forced = False
    if is_pid_alive(pid, expected_start_time=record.process_start_time):
        forced = True
        _terminate(pid, signal.SIGKILL)
    clear_pidfile(workspace)
    return {"running": False, "stopped": True, "pid": pid, "healthy": healthy, "forced": forced}


def spawn_daemon(workspace: Workspace, host: str, port: int) -> int:
    workspace.ensure_layout()
    log_path = daemon_log_path(workspace)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "chassis.cli.main", "daemon", "start", "--foreground", "--host", host, "--port", str(port), "--chassis-home", str(workspace.root)]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "env": workspace.confined_env(),
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    with log_path.open("ab") as log_fh:
        kwargs["stdout"] = log_fh
        kwargs["stderr"] = log_fh
        return subprocess.Popen(argv, **kwargs).pid
