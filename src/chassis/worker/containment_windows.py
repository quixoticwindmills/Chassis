"""Windows Job Object containment and named Win32 Event stop contract (`_worker-stop`)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Win32 constants
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS = 3
EVENT_MODIFY_STATE = 0x0002
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
ERROR_MORE_DATA = 234
CREATE_SUSPENDED = 0x00000004
CREATE_NEW_PROCESS_GROUP = 0x00000200
THREAD_SUSPEND_RESUME = 0x0002

_EVENT_SAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def stop_event_name(slot_id: str, port: int) -> str:
    """Return the canonical Win32 named Event used by `chassis _worker-stop`."""
    safe_slot = _EVENT_SAFE_RE.sub("_", slot_id.strip()) or "slot"
    return f"Local\\ChassisWorkerStop_{safe_slot}_{int(port)}"


class _Win32Backend:
    """Thin wrapper around Win32 kernel32 Job Object and Event APIs (injectable for tests)."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("Real Win32 backend is only available on Windows")
        self.kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    def create_kill_on_close_job(self) -> int:
        job = self.kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError("CreateJobObjectW failed")

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self.kernel32.SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self.close_handle(job)
            raise OSError("SetInformationJobObject(KILL_ON_JOB_CLOSE) failed")
        return int(job)

    def assign_process(self, job_handle: int, process_handle: int) -> None:
        ok = self.kernel32.AssignProcessToJobObject(job_handle, process_handle)
        if not ok:
            raise OSError("AssignProcessToJobObject failed")

    def query_job_pids(self, job_handle: int) -> set[int]:
        """Query all assigned PIDs in the Job Object, dynamically growing buffer on ERROR_MORE_DATA."""
        max_pids = 128
        for _ in range(5):

            class _PID_LIST(ctypes.Structure):
                _fields_ = [
                    ("NumberOfAssignedProcesses", ctypes.c_uint32),
                    ("NumberOfProcessIdsInList", ctypes.c_uint32),
                    ("ProcessIdList", ctypes.c_size_t * max_pids),
                ]

            buf = _PID_LIST()
            ok = self.kernel32.QueryInformationJobObject(
                job_handle,
                JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS,
                ctypes.byref(buf),
                ctypes.sizeof(buf),
                None,
            )
            if ok:
                count = min(int(buf.NumberOfProcessIdsInList), max_pids)
                return {int(buf.ProcessIdList[i]) for i in range(count) if buf.ProcessIdList[i]}
            err = int(self.kernel32.GetLastError())
            if err == ERROR_MORE_DATA and buf.NumberOfAssignedProcesses > max_pids:
                max_pids = int(buf.NumberOfAssignedProcesses) + 32
                continue
            return set()
        return set()

    def send_graceful_break(self, pid: int) -> bool:
        """Attempt graceful CTRL_BREAK_EVENT so Windows workers can flush prompt caches before kill."""
        ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
        if ctrl_break is None:
            return False
        try:
            os.kill(pid, ctrl_break)
            return True
        except Exception:
            return False

    def terminate_job(self, job_handle: int, exit_code: int = 1) -> None:
        self.kernel32.TerminateJobObject(job_handle, exit_code)

    def create_event(self, name: str) -> int:
        handle = self.kernel32.CreateEventW(None, True, False, name)
        if not handle:
            raise OSError(f"CreateEventW({name!r}) failed")
        return int(handle)

    def open_event(self, name: str) -> int:
        handle = self.kernel32.OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, False, name)
        if not handle:
            raise OSError(f"OpenEventW({name!r}) failed")
        return int(handle)

    def set_event(self, event_handle: int) -> None:
        if not self.kernel32.SetEvent(event_handle):
            raise OSError("SetEvent failed")

    def wait_event(self, event_handle: int, timeout_ms: int) -> bool:
        res = self.kernel32.WaitForSingleObject(event_handle, int(timeout_ms))
        return res == WAIT_OBJECT_0

    def close_handle(self, handle: int) -> None:
        if handle:
            self.kernel32.CloseHandle(handle)


@dataclass
class WindowsContainmentHandle:
    process: subprocess.Popen[bytes]
    job_handle: int
    stop_event_handle: int
    event_name: str
    backend: Any
    mode: str = "windows_job_object"

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> int | None:
        return self.process.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self.process.wait(timeout=timeout)

    def snapshot_pids(self) -> set[int]:
        pids = set(self.backend.query_job_pids(self.job_handle))
        pids.add(self.process.pid)
        return pids

    def start_stop_listener(self, on_stop: Callable[[], None], stop_flag: threading.Event) -> threading.Thread:
        """Listen for the named Win32 Event on a daemon thread and invoke `on_stop` when signaled."""

        def _watch() -> None:
            while not stop_flag.is_set():
                try:
                    if self.backend.wait_event(self.stop_event_handle, 100):
                        on_stop()
                        return
                except Exception:
                    return

        thread = threading.Thread(target=_watch, name=f"win-stop-{self.event_name}", daemon=True)
        thread.start()
        return thread

    def terminate_gracefully(
        self,
        *,
        grace_s: float = 5.0,
        snapshotted_pids: set[int] | None = None,
    ) -> set[int]:
        pids = set(snapshotted_pids) if snapshotted_pids is not None else self.snapshot_pids()
        if self.process.poll() is None:
            # Prefer graceful CTRL_BREAK_EVENT on Windows before falling back to hard termination
            sent_graceful = False
            send_fn = getattr(self.backend, "send_graceful_break", None)
            if callable(send_fn):
                with contextlib.suppress(Exception):
                    sent_graceful = bool(send_fn(self.process.pid))
            if not sent_graceful:
                with contextlib.suppress(Exception):
                    self.process.terminate()
            deadline = time.monotonic() + max(0.1, grace_s)
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    break
                time.sleep(0.05)

        with contextlib.suppress(Exception):
            self.backend.terminate_job(self.job_handle, 0)
        with contextlib.suppress(Exception):
            self.process.wait(timeout=2.0)
        self.close()
        return pids

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.backend.close_handle(self.stop_event_handle)
        with contextlib.suppress(Exception):
            self.backend.close_handle(self.job_handle)


def spawn_windows_contained(
    argv: list[str],
    *,
    env: dict[str, str],
    slot_id: str,
    port: int,
    cwd: str | Path | None = None,
    win32_backend: Any | None = None,
) -> WindowsContainmentHandle:
    """Spawn `argv` inside a Windows Job Object paired with its named Win32 stop Event."""
    backend = win32_backend if win32_backend is not None else _Win32Backend()
    job_handle = backend.create_kill_on_close_job()
    ev_name = stop_event_name(slot_id, port)
    event_handle = backend.create_event(ev_name)
    try:
        popen_kwargs: dict[str, Any] = {
            "env": env,
            "cwd": str(cwd) if cwd is not None else None,
        }
        if os.name == "nt" and win32_backend is None:
            # Create suspended + new process group so Job Object assignment is race-free
            # and CTRL_BREAK_EVENT targets only this worker's group.
            popen_kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
        proc = subprocess.Popen(argv, **popen_kwargs)
        proc_handle = int(getattr(proc, "_handle", proc.pid))
        backend.assign_process(job_handle, proc_handle)
        if os.name == "nt" and win32_backend is None:
            # Resume main thread after Job Object assignment completes
            with contextlib.suppress(Exception):
                import psutil

                psutil.Process(proc.pid).resume()
    except Exception:
        backend.close_handle(event_handle)
        backend.close_handle(job_handle)
        raise
    return WindowsContainmentHandle(
        process=proc,
        job_handle=job_handle,
        stop_event_handle=event_handle,
        event_name=ev_name,
        backend=backend,
    )


def signal_windows_worker_stop(
    slot_id: str,
    port: int,
    *,
    win32_backend: Any | None = None,
) -> bool:
    """Signal the named Win32 Event (`Local\\ChassisWorkerStop_<slot>_<port>`) to stop a worker."""
    backend = win32_backend if win32_backend is not None else _Win32Backend()
    ev_name = stop_event_name(slot_id, port)
    handle = backend.open_event(ev_name)
    try:
        backend.set_event(handle)
        return True
    finally:
        backend.close_handle(handle)
