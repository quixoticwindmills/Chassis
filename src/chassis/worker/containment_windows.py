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
from ctypes import wintypes
from dataclasses import dataclass, field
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
CREATE_NO_WINDOW = 0x08000000
THREAD_SUSPEND_RESUME = 0x0002

_EVENT_SAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def stop_event_name(config_id: str, port: int, nonce: str | None = None) -> str:
    """Return the canonical Win32 named Event; append `_8hex_nonce` when supplied."""
    safe_config = _EVENT_SAFE_RE.sub("_", config_id.strip()) or "config"
    base = f"Local\\ChassisWorkerStop_{safe_config}_{int(port)}"
    if nonce:
        if not re.fullmatch(r"[0-9a-fA-F]{8}", nonce):
            raise ValueError(f"nonce must be 8 hex chars, got {nonce!r}")
        return f"{base}_{nonce.lower()}"
    return base


class _Win32Backend:
    """Thin wrapper around Win32 kernel32 Job Object and Event APIs (injectable for tests)."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("Real Win32 backend is only available on Windows")
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._configure_prototypes()

    def _configure_prototypes(self) -> None:
        k32 = self.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE

        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        k32.SetInformationJobObject.restype = wintypes.BOOL

        k32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        k32.QueryInformationJobObject.restype = wintypes.BOOL

        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL

        k32.CreateEventW.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        k32.CreateEventW.restype = wintypes.HANDLE

        k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k32.OpenEventW.restype = wintypes.HANDLE

        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.SetEvent.restype = wintypes.BOOL

        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD

        k32.ResumeThread.argtypes = [wintypes.HANDLE]
        k32.ResumeThread.restype = wintypes.DWORD

        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL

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
            err = int(ctypes.get_last_error())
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
    _job: int | None = field(default=None, init=False, repr=False)
    _event: int | None = field(default=None, init=False, repr=False)
    _stop_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _stop_flag: threading.Event | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._job = self.job_handle
        self._event = self.stop_event_handle

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> int | None:
        return self.process.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self.process.wait(timeout=timeout)

    def snapshot_pids(self) -> set[int]:
        pids = set(self.backend.query_job_pids(self.job_handle)) if self._job else set()
        pids.add(self.process.pid)
        return pids

    def start_stop_listener(self, on_stop: Callable[[], None], stop_flag: threading.Event) -> threading.Thread:
        """Listen for the named Win32 Event on a daemon thread and invoke `on_stop` when signaled."""
        self._stop_flag = stop_flag

        def _watch() -> None:
            while not stop_flag.is_set():
                ev_handle = self._event
                if not ev_handle:
                    return
                try:
                    if self.backend.wait_event(ev_handle, 100):
                        on_stop()
                        return
                except Exception:
                    return

        thread = threading.Thread(target=_watch, name=f"win-stop-{self.event_name}", daemon=True)
        self._stop_thread = thread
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
        if self._stop_flag is not None:
            self._stop_flag.set()
        if (
            self._stop_thread is not None
            and self._stop_thread.is_alive()
            and self._stop_thread is not threading.current_thread()
        ):
            self._stop_thread.join(timeout=2.0)
        self._stop_thread = None
        if self._event:
            with contextlib.suppress(Exception):
                self.backend.close_handle(self._event)
        if self._job:
            with contextlib.suppress(Exception):
                self.backend.close_handle(self._job)
        self._event = None
        self._job = None
        self.stop_event_handle = 0
        self.job_handle = 0


def spawn_windows_contained(
    argv: list[str],
    *,
    env: dict[str, str],
    config_id: str,
    port: int,
    cwd: str | Path | None = None,
    win32_backend: Any | None = None,
    nonce: str | None = None,
) -> WindowsContainmentHandle:
    """Spawn `argv` inside a Windows Job Object paired with its named Win32 stop Event."""
    backend = win32_backend if win32_backend is not None else _Win32Backend()
    job_handle = backend.create_kill_on_close_job()
    ev_name = stop_event_name(config_id, port, nonce)
    event_handle = backend.create_event(ev_name)
    proc: subprocess.Popen[bytes] | None = None
    try:
        popen_kwargs: dict[str, Any] = {
            "env": env,
            "cwd": str(cwd) if cwd is not None else None,
        }
        if os.name == "nt" and win32_backend is None:
            # Create suspended + no window + new process group so Job Object assignment is race-free
            # and CTRL_BREAK_EVENT targets only this worker's group.
            popen_kwargs["creationflags"] = (
                CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
            )
        proc = subprocess.Popen(argv, **popen_kwargs)
        proc_handle = int(getattr(proc, "_handle", proc.pid))
        try:
            backend.assign_process(job_handle, proc_handle)
        except Exception:
            with contextlib.suppress(Exception):
                proc.terminate()
            with contextlib.suppress(Exception):
                proc.wait(timeout=2.0)
            raise
        if os.name == "nt" and win32_backend is None:
            # Resume main thread after Job Object assignment completes (never suppress failures)
            try:
                import psutil

                psutil.Process(proc.pid).resume()
            except Exception:
                with contextlib.suppress(Exception):
                    proc.terminate()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
                raise
    except Exception:
        with contextlib.suppress(Exception):
            backend.close_handle(event_handle)
        with contextlib.suppress(Exception):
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
    config_id: str,
    port: int,
    *,
    win32_backend: Any | None = None,
    nonce: str | None = None,
) -> bool:
    """Signal the named Win32 Event (`Local\\ChassisWorkerStop_<config>_<port>`) to stop a worker."""
    backend = win32_backend if win32_backend is not None else _Win32Backend()
    ev_name = stop_event_name(config_id, port, nonce)
    handle = backend.open_event(ev_name)
    try:
        backend.set_event(handle)
        return True
    finally:
        backend.close_handle(handle)
