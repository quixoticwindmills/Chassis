"""Active-trial telemetry sampling and process-memory helpers."""

from __future__ import annotations

import asyncio
import contextlib
import statistics
from pathlib import Path
from typing import Any

import psutil

from chassis.core.models import HardwareProfile, RunConfig
from chassis.hardware.probe import MIB, _safe_nvml_call


def _collect_pid_tree(pid: int | None) -> set[int]:
    """Return the worker PID plus all live descendant PIDs."""
    if pid is None or pid <= 0:
        return set()
    pids = {int(pid)}
    with contextlib.suppress(Exception):
        proc = psutil.Process(int(pid))
        for child in proc.children(recursive=True):
            with contextlib.suppress(Exception):
                pids.add(int(child.pid))
    return pids


def _snapshot_gpu_metrics(
    nvml: Any | None,
    hw: HardwareProfile,
    target_uuids: set[str],
    *,
    worker_pids: set[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read live per-GPU VRAM (preferring worker PID tree), temp, power, and throttle mask from NVML."""
    result: dict[str, dict[str, Any]] = {}

    def _fallback_zeros() -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for g in hw.gpus:
            if not target_uuids or g.gpu_uuid in target_uuids:
                out[g.gpu_uuid] = {
                    "gpu_uuid": g.gpu_uuid,
                    "pci_bus_id": g.pci_bus_id,
                    "gpu_name": g.name,
                    "vram_total_mib": g.vram_total_mib,
                    "vram_used_mib": 0,
                    "temp_c": None,
                    "power_w": None,
                    "power_limit_w": g.power_default_w,
                    "throttle_mask": 0,
                }
        return out

    try:
        import chassis.bench.runner as _runner

        with _runner.NvmlSession(nvml) as active_nvml:
            if active_nvml is None:
                return _fallback_zeros()
            temp_gpu = getattr(active_nvml, "NVML_TEMPERATURE_GPU", 0)
            count = int(_safe_nvml_call(active_nvml.nvmlDeviceGetCount, default=0) or 0)
            for idx in range(count):
                h = active_nvml.nvmlDeviceGetHandleByIndex(idx)
                raw_uuid = _safe_nvml_call(active_nvml.nvmlDeviceGetUUID, h, default=f"GPU-{idx}")
                uuid_str = raw_uuid.decode() if isinstance(raw_uuid, bytes) else str(raw_uuid)
                if target_uuids and uuid_str not in target_uuids:
                    continue
                gpu_info = hw.gpu_by_uuid(uuid_str)
                mem = _safe_nvml_call(active_nvml.nvmlDeviceGetMemoryInfo, h)
                vram_used_mib = int(mem.used // MIB) if mem else 0

                # Prefer per-process VRAM for the ephemeral worker PID tree so desktop VRAM on display GPUs
                # is not double-counted; fall back to device-level VRAM if the worker PID isn't reported.
                if worker_pids and hasattr(active_nvml, "nvmlDeviceGetComputeRunningProcesses"):
                    procs = _safe_nvml_call(active_nvml.nvmlDeviceGetComputeRunningProcesses, h)
                    if procs:
                        proc_bytes = 0
                        matched = False
                        for p in procs:
                            p_pid = getattr(p, "pid", None)
                            if p_pid is not None and int(p_pid) in worker_pids:
                                used_mem = getattr(p, "usedGpuMemory", None)
                                if isinstance(used_mem, int) and used_mem >= 0:
                                    proc_bytes += used_mem
                                    matched = True
                        if matched:
                            vram_used_mib = int(proc_bytes // MIB)

                temp_c = _safe_nvml_call(active_nvml.nvmlDeviceGetTemperature, h, temp_gpu)
                pwr_mw = _safe_nvml_call(active_nvml.nvmlDeviceGetPowerUsage, h)
                plim_mw = _safe_nvml_call(active_nvml.nvmlDeviceGetEnforcedPowerLimit, h)
                throttle = _safe_nvml_call(active_nvml.nvmlDeviceGetCurrentClocksThrottleReasons, h, default=0)
                result[uuid_str] = {
                    "gpu_uuid": uuid_str,
                    "pci_bus_id": gpu_info.pci_bus_id if gpu_info else f"0000:{idx:02x}:00.0",
                    "gpu_name": gpu_info.name if gpu_info else f"GPU {idx}",
                    "vram_total_mib": int(mem.total // MIB) if mem else (gpu_info.vram_total_mib if gpu_info else 0),
                    "vram_used_mib": vram_used_mib,
                    "temp_c": int(temp_c) if temp_c is not None else None,
                    "power_w": round(float(pwr_mw) / 1000.0, 2) if pwr_mw is not None else None,
                    "power_limit_w": round(float(plim_mw) / 1000.0, 2) if plim_mw is not None else None,
                    "throttle_mask": int(throttle or 0),
                }
    except Exception:
        return _fallback_zeros()
    return result or _fallback_zeros()


def _single_proc_anon_rss_bytes(proc: psutil.Process) -> int:
    """Measure anonymous RSS bytes (excluding mmap'd model weights) for a single process."""
    status_path = Path(f"/proc/{proc.pid}/status")
    if status_path.is_file():
        with contextlib.suppress(Exception):
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("RssAnon:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    with contextlib.suppress(Exception):
        full = proc.memory_full_info()
        uss = getattr(full, "uss", None)
        if isinstance(uss, int) and uss >= 0:
            return uss
    with contextlib.suppress(Exception):
        return int(proc.memory_info().rss)
    return 0


def _measure_process_rss_mib(pid: int | None) -> int:
    if pid is None or pid <= 0:
        return 0
    try:
        proc = psutil.Process(pid)
        total = _single_proc_anon_rss_bytes(proc)
        for child in proc.children(recursive=True):
            with contextlib.suppress(Exception):
                total += _single_proc_anon_rss_bytes(child)
        return int(total // MIB)
    except Exception:
        return 0


class _ActiveTrialSampler:
    """Async 150ms background sampler capturing live NVML VRAM/power/temp/throttle & anonymous RSS."""

    def __init__(
        self,
        *,
        nvml: Any | None,
        hw: HardwareProfile,
        target_uuids: set[str],
        worker_pid: int | None,
        interval_s: float = 0.15,
        initial_gpu: dict[str, dict[str, Any]] | None = None,
        initial_rss_mib: int = 0,
    ) -> None:
        self.nvml = nvml
        self.hw = hw
        self.target_uuids = target_uuids
        self.worker_pid = worker_pid
        self.interval_s = interval_s
        self.peak_rss_mib = int(initial_rss_mib)
        self.peak_gpu: dict[str, dict[str, Any]] = (
            {u: dict(m) for u, m in initial_gpu.items()} if initial_gpu else {}
        )
        self.start_temp_c: dict[str, int | None] = {
            u: m.get("temp_c") for u, m in self.peak_gpu.items()
        }
        self._power_samples: dict[str, list[float]] = {}
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def _merge_sample(self, snap: dict[str, dict[str, Any]], rss_mib: int) -> None:
        self.peak_rss_mib = max(self.peak_rss_mib, rss_mib)
        for u, cur in snap.items():
            if u not in self.start_temp_c and cur.get("temp_c") is not None:
                self.start_temp_c[u] = cur["temp_c"]
            if cur.get("power_w") is not None:
                self._power_samples.setdefault(u, []).append(float(cur["power_w"]))
            if u not in self.peak_gpu:
                self.peak_gpu[u] = dict(cur)
            else:
                self.peak_gpu[u]["vram_used_mib"] = max(
                    int(self.peak_gpu[u].get("vram_used_mib") or 0),
                    int(cur.get("vram_used_mib") or 0),
                )
                if cur.get("temp_c") is not None:
                    prev_t = self.peak_gpu[u].get("temp_c")
                    self.peak_gpu[u]["temp_c"] = (
                        cur["temp_c"] if prev_t is None else max(prev_t, cur["temp_c"])
                    )
                if cur.get("power_w") is not None:
                    prev_p = self.peak_gpu[u].get("power_w")
                    self.peak_gpu[u]["power_w"] = (
                        cur["power_w"] if prev_p is None else max(prev_p, cur["power_w"])
                    )
                self.peak_gpu[u]["throttle_mask"] = int(
                    self.peak_gpu[u].get("throttle_mask") or 0
                ) | int(cur.get("throttle_mask") or 0)

    def _poll_blocking(self) -> tuple[dict[str, dict[str, Any]], int]:
        pids = _collect_pid_tree(self.worker_pid)
        snap = _snapshot_gpu_metrics(self.nvml, self.hw, self.target_uuids, worker_pids=pids)
        rss = _measure_process_rss_mib(self.worker_pid)
        return snap, rss

    async def sample_once(self) -> None:
        snap, rss = await asyncio.to_thread(self._poll_blocking)
        self._merge_sample(snap, rss)

    async def _run(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(Exception):
                await self.sample_once()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._task, timeout=2.0)
            self._task = None

    def avg_power_w(self, gpu_uuid: str) -> float | None:
        samples = self._power_samples.get(gpu_uuid)
        if samples:
            return round(statistics.fmean(samples), 2)
        val = self.peak_gpu.get(gpu_uuid, {}).get("power_w")
        return float(val) if val is not None else None

    def total_active_power_w(self) -> float:
        total = 0.0
        for u in self.peak_gpu:
            avg_p = self.avg_power_w(u)
            if avg_p is not None:
                total += avg_p
        return total

    def gpu_metric_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "gpu_uuid": u,
                "pci_bus_id": m["pci_bus_id"],
                "gpu_name": m["gpu_name"],
                "vram_total_mib": m["vram_total_mib"],
                "peak_vram_mib": m["vram_used_mib"],
                "start_temp_c": self.start_temp_c.get(u),
                "peak_temp_c": m["temp_c"],
                "avg_power_w": self.avg_power_w(u),
                "power_limit_w": m["power_limit_w"],
                "throttle_mask": m["throttle_mask"],
            }
            for u, m in self.peak_gpu.items()
        ]

def _map_gpu_peaks_to_pools(
    peak_gpu: dict[str, dict[str, Any]],
    config: RunConfig,
    hw: HardwareProfile,
    *,
    peak_rss_mib: int = 0,
) -> dict[str, int]:
    """Map NVML GPU-UUID peak VRAM measurements (and host RSS for offloaded configs) to pool names."""
    uuid_to_pool: dict[str, str] = {g.gpu_uuid: g.pool for g in hw.gpus}
    for binding in config.placement.gpus:
        uuid_to_pool.setdefault(binding.gpu_uuid, binding.pool)

    peaks_by_pool: dict[str, int] = {}
    for gpu_uuid, metrics in peak_gpu.items():
        pool = uuid_to_pool.get(gpu_uuid)
        if pool:
            used = int(metrics.get("vram_used_mib") or 0)
            peaks_by_pool[pool] = max(peaks_by_pool.get(pool, 0), used)

    if peak_rss_mib > 0 and config.placement.offload_strategy != "vram_only":
        peaks_by_pool["ram"] = max(peaks_by_pool.get("ram", 0), int(peak_rss_mib))
    return peaks_by_pool
