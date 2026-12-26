"""Unit tests for NVML VRAM-release barrier error propagation and zombie-safe PID liveness."""

from __future__ import annotations

from unittest.mock import patch

from chassis.core.proc import is_pid_alive
from chassis.worker.containment_linux import LinuxContainmentHandle
from chassis.worker.nvml_barrier import NvmlBarrierResult, wait_for_nvml_vram_release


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
