"""Decoupled sibling supervision for llama-swap (`-watch-config`).

`llama-swap` runs independently of `chassis daemon` so daemon restarts/upgrades never
interrupt active client token streams or unload GPU VRAM.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import SettingsConfig, utc_now_iso
from chassis.core.proc import (
    capture_process_identity,
    is_pid_alive,
    read_process_cmdline,
    terminate_process,
)
from chassis.core.workspace import Workspace

_ROUTER_LOG_MAX_BYTES = 25 * 1024 * 1024  # 25 MiB


def _systemd_quote(value: str) -> str:
    """Quote an argument for systemd ExecStart= lines."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


@dataclass
class RouterProcessInfo:
    running: bool
    pid: int | None
    mode: str  # "detached_process" | "systemd_user" | "stopped"
    listen_addr: str
    config_path: str
    binary_path: str | None = None


def _is_pid_alive(pid: int, *, expected_start_time: float | None = None) -> bool:
    if pid <= 0:
        return False
    if os.name == "posix":
        # Reap direct children (e.g. Popen spawned by this process) so exited zombies
        # are not reported as still alive.
        with contextlib.suppress(ChildProcessError, OSError):
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                return False
    return is_pid_alive(pid, expected_start_time=expected_start_time)


def _pid_matches_router_record(pid: int, record: dict[str, Any]) -> bool:
    """Verify PID liveness, start_time, and cmdline to prevent PID-reuse false positives."""
    start_time = record.get("start_time")
    expected_st = float(start_time) if isinstance(start_time, (int, float)) else None
    if not _is_pid_alive(pid, expected_start_time=expected_st):
        return False
    cmdline = read_process_cmdline(pid)
    if cmdline:
        joined = " ".join(cmdline).lower()
        bin_path = str(record.get("binary_path") or "")
        bin_name = Path(bin_path).name.lower() if bin_path else ""
        if "llama-swap" not in joined and (not bin_name or bin_name not in joined):
            return False
    return True


def _build_router_env() -> dict[str, str]:
    """Build a minimal router environment free of control-plane secrets."""
    allowed_keys = (
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "SYSTEMDRIVE",
        "PROGRAMDATA",
        "CUDA_PATH",
    )
    env = {k: os.environ[k] for k in allowed_keys if k in os.environ}
    for key, val in os.environ.items():
        if key.upper().startswith("CUDA_PATH_V"):
            env[key] = val
    return env


class RouterLifecycleManager:
    """Starts, attaches to, and explicitly restarts the decoupled sibling `llama-swap` process."""

    def __init__(self, workspace: Workspace, settings: SettingsConfig | None = None, *, task_runner: Callable[[list[str]], Any] | None = None) -> None:
        self.workspace = workspace
        self.settings = settings or SettingsConfig()
        self.task_runner = task_runner

    def _run_task_cmd(self, argv: list[str]) -> Any:
        return (self.task_runner or (lambda a: subprocess.run(a, capture_output=True, text=True, check=False)))(argv)

    def try_windows_task(self, binary_path: Path, cfg_path: Path, addr: str) -> bool:
        """Register/run per-user Task Scheduler task; False on any failure."""
        try:
            if shutil.which("schtasks") is None:
                return False
            tr = f'"{binary_path.resolve()}" -config "{cfg_path}" -listen "{addr}" -watch-config'
            created = self._run_task_cmd(
                ["schtasks", "/Create", "/TN", "ChassisLlamaSwap", "/TR", tr, "/SC", "ONLOGON", "/RL", "LIMITED", "/F"]
            )
            if getattr(created, "returncode", 1) != 0:
                return False
            ran = self._run_task_cmd(["schtasks", "/Run", "/TN", "ChassisLlamaSwap"])
            return getattr(ran, "returncode", 1) == 0
        except Exception:
            return False

    @property
    def pid_file(self) -> Path:
        return self.workspace.runtime_dir / "llama-swap.pid.json"

    @property
    def log_file(self) -> Path:
        return self.workspace.logs_dir / "llama-swap.log"

    @property
    def default_listen_addr(self) -> str:
        return f"{self.settings.router_host}:{self.settings.router_port}"

    def _read_pid_record(self) -> dict[str, Any] | None:
        if not self.pid_file.exists():
            return None
        try:
            data = read_json(self.pid_file)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def status(self) -> RouterProcessInfo:
        record = self._read_pid_record()
        if record is None:
            return RouterProcessInfo(
                running=False,
                pid=None,
                mode="stopped",
                listen_addr=self.default_listen_addr,
                config_path=str(self.workspace.llama_swap_yaml),
            )
        if record.get("mode") == "windows_task_scheduler":
            running = False
            if self.task_runner is not None or shutil.which("schtasks") is not None:
                q = self._run_task_cmd(["schtasks", "/Query", "/TN", "ChassisLlamaSwap", "/FO", "LIST"])
                if getattr(q, "returncode", 1) == 0:
                    stdout = str(getattr(q, "stdout", "") or "")
                    running = ("Running" in stdout) if ("Status:" in stdout) else True
            if running:
                return RouterProcessInfo(
                    running=True,
                    pid=None,
                    mode="windows_task_scheduler",
                    listen_addr=str(record.get("listen_addr", self.default_listen_addr)),
                    config_path=str(record.get("config_path", self.workspace.llama_swap_yaml)),
                    binary_path=record.get("binary_path"),
                )
            self.pid_file.unlink(missing_ok=True)
            return RouterProcessInfo(
                running=False,
                pid=None,
                mode="stopped",
                listen_addr=self.default_listen_addr,
                config_path=str(self.workspace.llama_swap_yaml),
            )
        pid = int(record.get("pid", 0))
        if _pid_matches_router_record(pid, record):
            return RouterProcessInfo(
                running=True,
                pid=pid,
                mode=str(record.get("mode", "detached_process")),
                listen_addr=str(record.get("listen_addr", self.default_listen_addr)),
                config_path=str(record.get("config_path", self.workspace.llama_swap_yaml)),
                binary_path=record.get("binary_path"),
            )
        # Stale PID file cleanup
        self.pid_file.unlink(missing_ok=True)
        return RouterProcessInfo(
            running=False,
            pid=None,
            mode="stopped",
            listen_addr=self.default_listen_addr,
            config_path=str(self.workspace.llama_swap_yaml),
        )

    def ensure_running(
        self,
        binary_path: Path,
        config_path: Path | None = None,
        *,
        listen_addr: str | None = None,
    ) -> RouterProcessInfo:
        """Attach to an existing sibling llama-swap or launch a new detached sibling with `-watch-config`."""
        current = self.status()
        if current.running:
            return current

        self.workspace.ensure_layout()
        cfg_path = (config_path or self.workspace.llama_swap_yaml).resolve()
        addr = listen_addr or self.default_listen_addr

        argv = [
            str(binary_path.resolve()),
            "-config",
            str(cfg_path),
            "-listen",
            addr,
            "-watch-config",
        ]

        if os.name == "nt" and self.try_windows_task(binary_path, cfg_path, addr):
            atomic_write_json(self.pid_file, {"pid": 0, "start_time": None, "mode": "windows_task_scheduler", "listen_addr": addr, "config_path": str(cfg_path), "binary_path": str(binary_path.resolve()), "started_at": utc_now_iso()})
            return RouterProcessInfo(running=True, pid=None, mode="windows_task_scheduler", listen_addr=addr, config_path=str(cfg_path), binary_path=str(binary_path.resolve()))

        popen_kwargs: dict[str, Any] = {
            "env": _build_router_env(),
            "stdin": subprocess.DEVNULL,
            "close_fds": True,
        }
        if os.name == "nt":
            creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            popen_kwargs["creationflags"] = creationflags
        else:
            popen_kwargs["start_new_session"] = True

        self._rotate_log_if_needed()
        with self.log_file.open("ab") as log_fh:
            popen_kwargs["stdout"] = log_fh
            popen_kwargs["stderr"] = log_fh
            proc = subprocess.Popen(argv, **popen_kwargs)

        ident = capture_process_identity(proc.pid)
        atomic_write_json(
            self.pid_file,
            {
                "pid": proc.pid,
                "start_time": ident.start_time,
                "mode": "detached_process",
                "listen_addr": addr,
                "config_path": str(cfg_path),
                "binary_path": str(binary_path.resolve()),
                "started_at": utc_now_iso(),
            },
        )
        return RouterProcessInfo(
            running=True,
            pid=proc.pid,
            mode="detached_process",
            listen_addr=addr,
            config_path=str(cfg_path),
            binary_path=str(binary_path.resolve()),
        )

    def stop(self, *, grace_s: float = 30.0) -> bool:
        """Explicitly stop the sibling llama-swap service (grace_s exceeds unloadTimeout=25s)."""
        info = self.status()
        if info.running and info.mode == "windows_task_scheduler":
            with contextlib.suppress(Exception):
                self._run_task_cmd(["schtasks", "/End", "/TN", "ChassisLlamaSwap"])
            self.pid_file.unlink(missing_ok=True)
            return True
        if not info.running or info.pid is None:
            self.pid_file.unlink(missing_ok=True)
            return False

        pid = info.pid
        record = self._read_pid_record() or {}
        expected_st = float(record["start_time"]) if isinstance(record.get("start_time"), (int, float)) else None
        if not _is_pid_alive(pid, expected_start_time=expected_st):
            self.pid_file.unlink(missing_ok=True)
            return False
        # Start-time-verified terminate (SIGTERM -> SIGKILL escalation inside).
        terminate_process(pid, expected_start_time=expected_st, grace_s=grace_s)
        if _is_pid_alive(pid, expected_start_time=expected_st):
            # Identity still matches after grace: final SIGKILL via terminate with 0 grace
            # (terminate_process would re-terminate; do raw kill guarded by identity).
            if os.name == "posix":
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
            else:
                with contextlib.suppress(Exception):
                    import psutil

                    psutil.Process(pid).kill()

        self.pid_file.unlink(missing_ok=True)
        return True

    def restart(
        self,
        binary_path: Path,
        config_path: Path | None = None,
        *,
        listen_addr: str | None = None,
    ) -> RouterProcessInfo:
        """Restart the sibling llama-swap service (e.g. during `chassis update promote llama-swap`)."""
        self.stop()
        return self.ensure_running(binary_path, config_path, listen_addr=listen_addr)

    def _rotate_log_if_needed(self, max_bytes: int = _ROUTER_LOG_MAX_BYTES) -> None:
        """Rotate llama-swap.log to llama-swap.log.1 before launch if it exceeds max_bytes."""
        try:
            if self.log_file.is_file() and self.log_file.stat().st_size > max_bytes:
                backup = self.log_file.with_name(f"{self.log_file.name}.1")
                os.replace(self.log_file, backup)
        except OSError:
            pass

    def render_systemd_user_unit(
        self,
        binary_path: Path,
        *,
        listen_addr: str | None = None,
    ) -> str:
        """Render a decoupled Linux `systemd --user` service unit for llama-swap."""
        addr = listen_addr or self.default_listen_addr
        bin_quoted = _systemd_quote(str(binary_path.resolve()))
        cfg_quoted = _systemd_quote(str(self.workspace.llama_swap_yaml.resolve()))
        addr_quoted = _systemd_quote(addr)
        return (
            "[Unit]\n"
            "Description=Chassis Inference Router (llama-swap)\n"
            "After=network.target\n\n"
            "[Service]\n"
            "Type=simple\n"
            "OOMPolicy=continue\n"
            f"ExecStart={bin_quoted} -config {cfg_quoted} "
            f"-listen {addr_quoted} -watch-config\n"
            "Restart=on-failure\n"
            "RestartSec=2\n\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
