"""Unit tests for NVML VRAM-release barrier error propagation and zombie-safe PID liveness."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from chassis.core.proc import is_pid_alive
from chassis.worker.containment_linux import LinuxContainmentHandle
from chassis.worker.nvml_barrier import (
    NvmlBarrierResult,
    snapshot_host_pids,
    wait_for_nvml_vram_release,
)


class _QueryErrorNvml:
    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        pass

    def nvmlDeviceGetHandleByUUID(self, _uuid: str) -> object:
        return object()

    def nvmlDeviceGetCount(self) -> int:
        return 1

    def nvmlDeviceGetHandleByIndex(self, _idx: int) -> object:
        return object()

    def nvmlDeviceGetComputeRunningProcesses(self, _handle: object) -> list[object]:
        raise RuntimeError("NVML_ERROR_GPU_IS_LOST")

    def nvmlDeviceGetGraphicsRunningProcesses(self, _handle: object) -> list[object]:
        return []


def _fake_proc_root(tmp_path: Path, pid: int, ppid: int) -> Path:
    proc_root = tmp_path / "proc"
    entry = proc_root / str(pid)
    entry.mkdir(parents=True)
    (entry / "stat").write_text(f"{pid} (worker) S {ppid} 0 0 0\n", encoding="utf-8")
    return proc_root


def test_snapshot_host_pids_ignores_shared_cgroup_when_unit_name_is_none(tmp_path: Path) -> None:
    proc_root = _fake_proc_root(tmp_path, 1000, 1)
    child = proc_root / "1001"
    child.mkdir()
    (child / "stat").write_text("1001 (child) S 1000 0 0 0\n", encoding="utf-8")
    shared_cgroup = tmp_path / "user.slice" / "ide.scope" / "cgroup.procs"
    shared_cgroup.parent.mkdir(parents=True)
    shared_cgroup.write_text("9999\n1000\n", encoding="utf-8")
    with patch(
        "chassis.worker.nvml_barrier.find_linux_cgroup_procs_path",
        return_value=shared_cgroup,
    ):
        pids = snapshot_host_pids(1000, proc_root=proc_root)
    assert 9999 not in pids  # parent/IDE PID from shared cgroup must not leak in
    assert {1000, 1001} <= pids
    assert os.getpid() not in pids


def test_snapshot_host_pids_reads_cgroup_when_unit_name_matches(tmp_path: Path) -> None:
    proc_root = _fake_proc_root(tmp_path, 1000, 1)
    dedicated = tmp_path / "chassis-slot-test-1234-ab12.scope" / "cgroup.procs"
    dedicated.parent.mkdir(parents=True)
    dedicated.write_text("1000\n2000\n", encoding="utf-8")
    with patch(
        "chassis.worker.nvml_barrier.find_linux_cgroup_procs_path",
        return_value=dedicated,
    ):
        pids = snapshot_host_pids(
            1000, unit_name="chassis-slot-test-1234-ab12", proc_root=proc_root
        )
    assert 2000 in pids


def test_snapshot_host_pids_explicit_cgroup_requires_unit_match(tmp_path: Path) -> None:
    proc_root = _fake_proc_root(tmp_path, 1000, 1)
    shared = tmp_path / "ide.scope" / "cgroup.procs"
    shared.parent.mkdir(parents=True)
    shared.write_text("9999\n", encoding="utf-8")
    assert 9999 not in snapshot_host_pids(
        1000, cgroup_procs_path=shared, unit_name="chassis-slot-x", proc_root=proc_root
    )
    assert 9999 in snapshot_host_pids(1000, cgroup_procs_path=shared, proc_root=proc_root)


def test_nvml_query_exception_returns_released_false_with_error() -> None:
    result = wait_for_nvml_vram_release(
        {4242},
        ["GPU-0000"],
        timeout_s=1.0,
        nvml_backend=_QueryErrorNvml(),
    )
    assert isinstance(result, NvmlBarrierResult)
    assert result.released is False
    assert result.nvml_available is True
    assert result.error is not None
    assert "NVML_ERROR_GPU_IS_LOST" in result.error


def test_nvml_init_exception_returns_released_false_with_error() -> None:
    class _InitErrorNvml:
        def nvmlInit(self) -> None:
            raise RuntimeError("NVML_ERROR_DRIVER_NOT_LOADED")

        def nvmlShutdown(self) -> None:
            pass

    result = wait_for_nvml_vram_release(
        {4242},
        ["GPU-0000"],
        timeout_s=1.0,
        nvml_backend=_InitErrorNvml(),
    )
    assert result.released is False
    assert result.error is not None
    assert "NVML_ERROR_DRIVER_NOT_LOADED" in result.error


def test_zombie_pid_ignored_by_is_pid_alive_and_any_pid_alive() -> None:
    with patch("chassis.core.proc.read_proc_stat_fields", return_value=("Z", 12345)):
        assert is_pid_alive(99999) is False
        assert LinuxContainmentHandle._any_pid_alive({99999}) is False

    with patch("chassis.core.proc.read_proc_stat_fields", return_value=("X", 12345)):
        assert is_pid_alive(99999) is False

    with patch("chassis.core.proc.read_proc_stat_fields", return_value=("S", 12345)):
        assert is_pid_alive(99999, expected_start_time=12345.0) is True
        assert is_pid_alive(99999, expected_start_time=99999.0) is False
