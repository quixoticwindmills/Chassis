"""Linux orphan-proof worker containment: systemd --user scope with setsid + PR_SET_PDEATHSIG fallback."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from chassis.core.config_store import atomic_write_text
from chassis.core.proc import ProcessIdentity, capture_process_identity, is_pid_alive
from chassis.worker.nvml_barrier import (
    collect_linux_descendant_pids,
    find_linux_cgroup_procs_path,
    read_cgroup_pids,
)

PR_SET_PDEATHSIG = 1
_UNIT_SAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _set_pdeathsig_and_setsid() -> None:
    """Child preexec_fn: create new session/pgrp and deliver SIGTERM if parent shim dies."""
    os.setsid()
    with contextlib.suppress(Exception):
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)


def has_user_systemd() -> bool:
    """Return True if `systemd-run --user` and a user D-Bus session are usable."""
    if os.name != "posix" or shutil.which("systemd-run") is None:
        return False
    if not os.environ.get("XDG_RUNTIME_DIR") and not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return False
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-system-running"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        state = (proc.stdout or "").strip().lower()
        return state in {"running", "degraded", "starting"}
    except Exception:
        return False


def _sanitize_unit_name(config_id: str, port: int) -> str:
    safe = _UNIT_SAFE_RE.sub("-", config_id).strip("-") or "config"
    suffix = uuid.uuid4().hex[:6]
    return f"chassis-config-{safe}-{port}-{suffix}"


@dataclass
class LinuxContainmentHandle:
    process: subprocess.Popen[bytes]
    mode: str  # "systemd_user_scope" | "setsid_pdeathsig"
    unit_name: str | None = None
    cgroup_procs_path: Path | None = None

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> int | None:
        return self.process.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self.process.wait(timeout=timeout)

    def snapshot_pids(self) -> set[int]:
        """Snapshot all active host PIDs in this worker's dedicated cgroup (if any) and /proc descendant tree."""
        pids: set[int] = set()
        # ONLY read cgroup.procs when running inside our own dedicated transient systemd scope!
        # In setsid_pdeathsig fallback mode, the child shares the parent's cgroup.
        if self.mode == "systemd_user_scope" and self.unit_name:
            if self.cgroup_procs_path is None:
                candidate = find_linux_cgroup_procs_path(self.process.pid)
                if candidate is not None and self.unit_name in str(candidate):
                    self.cgroup_procs_path = candidate
            if self.cgroup_procs_path is not None and self.unit_name in str(self.cgroup_procs_path):
                pids.update(read_cgroup_pids(self.cgroup_procs_path))
        pids.update(collect_linux_descendant_pids(self.process.pid))
        pids.discard(os.getpid())
        return pids

    def snapshot_identities(self) -> dict[int, ProcessIdentity]:
        """Snapshot active PIDs mapped to their OS `ProcessIdentity` (pid + start_time)."""
        return {pid: capture_process_identity(pid) for pid in self.snapshot_pids()}

    def terminate_gracefully(
        self,
        *,
        grace_s: float = 5.0,
        snapshotted_pids: set[int] | None = None,
        pid_identities: dict[int, ProcessIdentity] | None = None,
    ) -> set[int]:
        """Send SIGTERM to scope/process group, wait up to `grace_s`, then force-kill survivors."""
        identities = dict(pid_identities) if pid_identities is not None else {}
        pids = set(snapshotted_pids) if snapshotted_pids is not None else set(identities.keys()) or self.snapshot_pids()

        def _signal_verified_pids(sig: int) -> None:
            for pid in pids:
                if pid <= 0 or pid == os.getpid():
                    continue
                ident = identities.get(pid)
                expected = ident.start_time if ident is not None else None
                if not is_pid_alive(pid, expected_start_time=expected):
                    continue
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, sig)

        if self.process.poll() is None:
            if self.mode == "systemd_user_scope" and self.unit_name:
                with contextlib.suppress(Exception):
                    subprocess.run(
                        ["systemctl", "--user", "kill", "--signal=SIGTERM", f"{self.unit_name}.scope"],
                        capture_output=True,
                        timeout=2,
                        check=False,
                    )
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, signal.SIGTERM)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                self.process.terminate()
            _signal_verified_pids(signal.SIGTERM)

        deadline = time.monotonic() + max(0.1, grace_s)
        while time.monotonic() < deadline:
            if self.process.poll() is not None and not self._any_pid_alive(pids, identities):
                return pids
            time.sleep(0.05)

        # Escalate to SIGKILL for any stubborn survivors
        if self.mode == "systemd_user_scope" and self.unit_name:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["systemctl", "--user", "kill", "--signal=SIGKILL", f"{self.unit_name}.scope"],
                    capture_output=True,
                    timeout=2,
                    check=False,
                )
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, signal.SIGKILL)
        _signal_verified_pids(signal.SIGKILL)
        with contextlib.suppress(Exception):
            self.process.wait(timeout=2.0)
        return pids

    @staticmethod
    def _any_pid_alive(
        pids: set[int],
        pid_identities: dict[int, ProcessIdentity] | None = None,
    ) -> bool:
        for pid in pids:
            if pid <= 0 or pid == os.getpid():
                continue
            ident = pid_identities.get(pid) if pid_identities is not None else None
            expected = ident.start_time if ident is not None else None
            if is_pid_alive(pid, expected_start_time=expected):
                return True
        return False


def spawn_linux_contained(
    argv: list[str],
    *,
    env: dict[str, str],
    config_id: str,
    port: int,
    cwd: str | Path | None = None,
    prefer_systemd: bool = True,
    env_dir: Path | None = None,
) -> LinuxContainmentHandle:
    """Spawn `argv` inside a Linux systemd --user transient scope or setsid+PR_SET_PDEATHSIG fallback."""
    if not argv:
        raise ValueError("Worker argv must not be empty")

    use_systemd = prefer_systemd and has_user_systemd()
    if use_systemd:
        unit_name = _sanitize_unit_name(config_id, port)
        # Pass the strict allowlisted worker env via a chmod-0600 file consumed & unlinked by
        # `_env_exec` so worker env values NEVER appear in `/proc/<pid>/cmdline`.
        target_dir = env_dir if env_dir is not None else Path(tempfile.gettempdir())
        target_dir.mkdir(parents=True, exist_ok=True)
        env_file = target_dir / f".env_{unit_name}.json"
        atomic_write_text(env_file, json.dumps(env), mode=0o600)

        # systemd-run itself only needs minimal D-Bus / XDG_RUNTIME_DIR vars to talk to user systemd
        systemd_env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "USER", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
            if k in os.environ
        }
        full_argv = [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "--collect",
            f"--unit={unit_name}",
            "--",
            sys.executable,
            "-m",
            "chassis.worker._env_exec",
            str(env_file),
            "--",
            *argv,
        ]
        proc = subprocess.Popen(
            full_argv,
            env=systemd_env,
            cwd=str(cwd) if cwd is not None else None,
            start_new_session=True,
        )
        cgroup_path = find_linux_cgroup_procs_path(proc.pid)
        if cgroup_path is not None and unit_name not in str(cgroup_path):
            cgroup_path = None
        return LinuxContainmentHandle(
            process=proc,
            mode="systemd_user_scope",
            unit_name=unit_name,
            cgroup_procs_path=cgroup_path,
        )

    proc = subprocess.Popen(
        argv,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        preexec_fn=_set_pdeathsig_and_setsid,
    )
    return LinuxContainmentHandle(
        process=proc,
        mode="setsid_pdeathsig",
        unit_name=None,
        cgroup_procs_path=None,
    )
