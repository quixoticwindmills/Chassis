"""Decoupled sibling supervision for llama-swap (`-watch-config`).

`llama-swap` runs independently of `chassis daemon` so daemon restarts/upgrades never
interrupt active client token streams or unload GPU VRAM.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import SettingsConfig, utc_now_iso
from chassis.core.workspace import Workspace


@dataclass
class RouterProcessInfo:
    running: bool
    pid: int | None
    mode: str  # "detached_process" | "systemd_user" | "stopped"
    listen_addr: str
    config_path: str
    binary_path: str | None = None


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "posix":
        # Reap direct children (e.g. Popen spawned by this process) so exited zombies
        # are not reported as still alive by os.kill(pid, 0).
        with contextlib.suppress(ChildProcessError, OSError):
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                return False
        # Also detect unreaped zombies on Linux via /proc/<pid>/stat
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.exists():
            with contextlib.suppress(OSError):
                stat_text = stat_path.read_text(encoding="utf-8", errors="ignore")
                rparen = stat_text.rfind(")")
                if rparen != -1:
                    fields = stat_text[rparen + 2 :].split()
                    if fields and fields[0] == "Z":
                        return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    try:
        import psutil

        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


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
    )
    return {k: os.environ[k] for k in allowed_keys if k in os.environ}


class RouterLifecycleManager:
    """Starts, attaches to, and explicitly restarts the decoupled sibling `llama-swap` process."""

    def __init__(self, workspace: Workspace, settings: SettingsConfig | None = None) -> None:
        self.workspace = workspace
        self.settings = settings or SettingsConfig()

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
        pid = int(record.get("pid", 0))
        if _is_pid_alive(pid):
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

        with self.log_file.open("ab") as log_fh:
            popen_kwargs["stdout"] = log_fh
            popen_kwargs["stderr"] = log_fh
            proc = subprocess.Popen(argv, **popen_kwargs)

        atomic_write_json(
            self.pid_file,
            {
                "pid": proc.pid,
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

    def stop(self, *, grace_s: float = 20.0) -> bool:
        """Explicitly stop the sibling llama-swap service (grace_s exceeds unloadTimeout=15s)."""
        info = self.status()
        if not info.running or info.pid is None:
            self.pid_file.unlink(missing_ok=True)
            return False

        pid = info.pid
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
        else:
            with contextlib.suppress(Exception):
                import psutil

                psutil.Process(pid).terminate()

        deadline = time.monotonic() + max(0.2, grace_s)
        while time.monotonic() < deadline:
            if not _is_pid_alive(pid):
                break
            time.sleep(0.05)

        if _is_pid_alive(pid):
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

    def render_systemd_user_unit(
        self,
        binary_path: Path,
        *,
        listen_addr: str | None = None,
    ) -> str:
        """Render a decoupled Linux `systemd --user` service unit for llama-swap."""
        addr = listen_addr or self.default_listen_addr
        return (
            "[Unit]\n"
            "Description=Chassis Inference Router (llama-swap)\n"
            "After=network.target\n\n"
            "[Service]\n"
            "Type=simple\n"
            "OOMPolicy=continue\n"
            f"ExecStart={binary_path.resolve()} -config {self.workspace.llama_swap_yaml.resolve()} "
            f"-listen {addr} -watch-config\n"
            "Restart=on-failure\n"
            "RestartSec=2\n\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
