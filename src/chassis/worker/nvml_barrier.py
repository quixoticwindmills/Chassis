"""Pre-kill PID snapshotting and lazy-imported NVML VRAM-release barrier."""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chassis.hardware.nvml import NvmlSession


@dataclass
class NvmlBarrierResult:
    released: bool
    snapshotted_pids: set[int] = field(default_factory=set)
    remaining_pids: set[int] = field(default_factory=set)
    elapsed_s: float = 0.0
    timed_out: bool = False
    nvml_available: bool = True
    error: str | None = None


def read_cgroup_pids(cgroup_procs_path: Path) -> set[int]:
    """Read host PIDs from a Linux cgroup.procs file if readable."""
    pids: set[int] = set()
    if not cgroup_procs_path.is_file():
        return pids
    with contextlib.suppress(OSError, ValueError):
        for line in cgroup_procs_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.isdigit():
                pids.add(int(line))
    return pids


def find_linux_cgroup_procs_path(pid: int) -> Path | None:
    """Resolve the cgroup v2 `cgroup.procs` path for a Linux PID if present."""
    cgroup_file = Path(f"/proc/{pid}/cgroup")
    if not cgroup_file.is_file():
        return None
    try:
        for line in cgroup_file.read_text(encoding="utf-8").splitlines():
            # cgroup v2 unified hierarchy line looks like `0::/user.slice/...`
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                rel = parts[2].lstrip("/")
                candidate = Path("/sys/fs/cgroup") / rel / "cgroup.procs"
                if candidate.is_file():
                    return candidate
    except OSError:
        return None
    return None


def collect_linux_descendant_pids(root_pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    """Walk `/proc` to collect `root_pid` and all recursive descendant PIDs."""
    children_by_ppid: dict[int, list[int]] = {}
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            stat_path = entry / "stat"
            try:
                raw = stat_path.read_text(encoding="utf-8")
                # Format: `<pid> (<comm>) <state> <ppid> ...`; comm may contain spaces/parens
                rparen = raw.rfind(")")
                if rparen == -1:
                    continue
                fields = raw[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_by_ppid.setdefault(ppid, []).append(pid)
            except (OSError, ValueError):
                continue

    result: set[int] = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        for child in children_by_ppid.get(current, ()):
            if child not in result:
                result.add(child)
                stack.append(child)
    return result


def wait_for_nvml_vram_release(
    snapshotted_pids: set[int],
    target_gpu_uuids: list[str] | None = None,
    *,
    timeout_s: float = 7.0,
    poll_interval_s: float = 0.05,
    nvml_backend: Any | None = None,
) -> NvmlBarrierResult:
    """Lazy-import pynvml during teardown and wait until all snapshotted PIDs leave target GPUs."""
    started = time.monotonic()
    pids = {int(p) for p in snapshotted_pids if int(p) > 0}
    if not pids:
        return NvmlBarrierResult(released=True, snapshotted_pids=set(), elapsed_s=0.0)

    try:
        with NvmlSession(nvml_backend) as nvml:
            if nvml is None:
                return NvmlBarrierResult(
                    released=True,
                    snapshotted_pids=pids,
                    elapsed_s=round(time.monotonic() - started, 4),
                    nvml_available=False,
                )

            handles: list[Any] = []
            last_error: Exception | None = None
            if target_gpu_uuids:
                for uuid in target_gpu_uuids:
                    try:
                        handles.append(nvml.nvmlDeviceGetHandleByUUID(uuid))
                    except Exception as exc:
                        last_error = exc
            if not handles:
                try:
                    count = int(nvml.nvmlDeviceGetCount())
                except Exception as exc:
                    return NvmlBarrierResult(
                        released=False,
                        snapshotted_pids=pids,
                        remaining_pids=pids,
                        elapsed_s=round(time.monotonic() - started, 4),
                        timed_out=False,
                        nvml_available=True,
                        error=str(exc),
                    )
                for idx in range(count):
                    try:
                        handles.append(nvml.nvmlDeviceGetHandleByIndex(idx))
                    except Exception as exc:
                        last_error = exc

            if not handles and last_error is not None:
                return NvmlBarrierResult(
                    released=False,
                    snapshotted_pids=pids,
                    remaining_pids=pids,
                    elapsed_s=round(time.monotonic() - started, 4),
                    timed_out=False,
                    nvml_available=True,
                    error=str(last_error),
                )

            deadline = started + max(0.05, timeout_s)
            remaining: set[int] = set(pids)

            while True:
                active_on_gpus: set[int] = set()
                for handle in handles:
                    compute_fn = getattr(nvml, "nvmlDeviceGetComputeRunningProcesses", None)
                    if compute_fn is not None:
                        try:
                            for proc in compute_fn(handle) or ():
                                proc_pid = getattr(proc, "pid", None)
                                if proc_pid is not None:
                                    active_on_gpus.add(int(proc_pid))
                        except Exception as exc:
                            return NvmlBarrierResult(
                                released=False,
                                snapshotted_pids=pids,
                                remaining_pids=remaining,
                                elapsed_s=round(time.monotonic() - started, 4),
                                timed_out=False,
                                nvml_available=True,
                                error=str(exc),
                            )
                    # Graphics process queries are unsupported on headless /
                    # compute-only GPUs (NVMLError_NotSupported): treat as empty.
                    graphics_fn = getattr(nvml, "nvmlDeviceGetGraphicsRunningProcesses", None)
                    if graphics_fn is not None:
                        try:
                            graphics_procs = graphics_fn(handle) or ()
                        except Exception:
                            graphics_procs = ()
                        for proc in graphics_procs:
                            proc_pid = getattr(proc, "pid", None)
                            if proc_pid is not None:
                                active_on_gpus.add(int(proc_pid))

                remaining = pids.intersection(active_on_gpus)
                if not remaining:
                    return NvmlBarrierResult(
                        released=True,
                        snapshotted_pids=pids,
                        remaining_pids=set(),
                        elapsed_s=round(time.monotonic() - started, 4),
                        timed_out=False,
                        nvml_available=True,
                    )

                now = time.monotonic()
                if now >= deadline:
                    return NvmlBarrierResult(
                        released=False,
                        snapshotted_pids=pids,
                        remaining_pids=remaining,
                        elapsed_s=round(now - started, 4),
                        timed_out=True,
                        nvml_available=True,
                    )
                time.sleep(min(poll_interval_s, max(0.005, deadline - now)))
    except Exception as exc:
        return NvmlBarrierResult(
            released=False,
            snapshotted_pids=pids,
            remaining_pids=pids,
            elapsed_s=round(time.monotonic() - started, 4),
            timed_out=False,
            nvml_available=True,
            error=str(exc),
        )


def snapshot_host_pids(
    root_pid: int,
    *,
    cgroup_procs_path: Path | None = None,
    unit_name: str | None = None,
    proc_root: Path = Path("/proc"),
) -> set[int]:
    """Snapshot host-namespace PIDs from a dedicated cgroup.procs (if proven) union /proc descendants.

    Never reads a shared/parent cgroup: `cgroup.procs` is only consulted when
    `cgroup_procs_path` is explicitly passed (and, if `unit_name` is also passed,
    contains `unit_name`), or when `unit_name` is explicitly passed and the
    PID's discovered cgroup path contains `unit_name`. With neither argument,
    only the /proc descendant tree is used. Never returns sandbox-internal PIDs:
    callers pass the host PID of the bwrap/systemd scope.
    """
    pids: set[int] = set()
    effective: Path | None = None
    if cgroup_procs_path is not None:
        if unit_name is None or unit_name in str(cgroup_procs_path):
            effective = cgroup_procs_path
    elif unit_name is not None:
        candidate = find_linux_cgroup_procs_path(root_pid)
        if candidate is not None and unit_name in str(candidate):
            effective = candidate
    if effective is not None:
        pids.update(read_cgroup_pids(effective))
    pids.update(collect_linux_descendant_pids(root_pid, proc_root=proc_root))
    pids.discard(os.getpid())
    return pids
