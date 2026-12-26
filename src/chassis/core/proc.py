"""Cross-platform process identity, liveness, and zombie-safe PID helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcessIdentity:
    """Stable process identity combining PID with OS start-time ticks/timestamp."""

    pid: int
    start_time: float | None = None


def read_proc_stat_fields(pid: int) -> tuple[str, int] | None:
    """On Linux, parse `(state, starttime_ticks)` from `/proc/<pid>/stat`."""
    if os.name != "posix":
        return None
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    rest = raw[rparen + 2 :].split()
    if len(rest) < 20:
        return None
    state = rest[0]
    try:
        # Field 22 (1-indexed) is starttime; after `)` (field 2), index 0 is field 3 (state),
        # so index 19 is field 22 (starttime in clock ticks).
        starttime = int(rest[19])
    except ValueError:
        return None
    return state, starttime


def get_process_start_time(pid: int) -> float | None:
    """Return a monotonic/epoch start-time token for `pid`, or None if unavailable."""
    if pid <= 0:
        return None
    linux_stat = read_proc_stat_fields(pid)
    if linux_stat is not None:
        return float(linux_stat[1])
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def capture_process_identity(pid: int) -> ProcessIdentity:
    """Capture `(pid, start_time)` immediately after process spawn/discovery."""
    return ProcessIdentity(pid=pid, start_time=get_process_start_time(pid))


def is_pid_alive(pid: int, *, expected_start_time: float | None = None) -> bool:
    """Return True iff `pid` is alive, not a zombie/dead process, and matches `expected_start_time`."""
    if pid <= 0:
        return False
    linux_stat = read_proc_stat_fields(pid)
    if linux_stat is not None:
        state, starttime = linux_stat
        if state in {"Z", "X", "x"}:
            return False
        return not (
            expected_start_time is not None and float(starttime) != float(expected_start_time)
        )

    if os.name == "posix":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        if expected_start_time is not None:
            cur = get_process_start_time(pid)
            if cur is not None and abs(cur - expected_start_time) > 1.0:
                return False
        return True

    try:
        import psutil

        proc = psutil.Process(pid)
        if not proc.is_running():
            return False
        if proc.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
            return False
        return not (
            expected_start_time is not None
            and abs(proc.create_time() - expected_start_time) > 1.0
        )
    except Exception:
        return False


def read_process_cmdline(pid: int) -> list[str]:
    """Return the process command line tokens for `pid` (empty list if unreadable)."""
    if pid <= 0:
        return []
    if os.name == "posix":
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        try:
            raw = cmdline_path.read_bytes()
            if raw:
                return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]
        except OSError:
            pass
    try:
        import psutil

        return list(psutil.Process(pid).cmdline())
    except Exception:
        return []
