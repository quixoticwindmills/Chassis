"""1 Hz async telemetry collector, 1m rollup scheduler, and Dynamic VRAM Drift detector."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import psutil

from chassis.core.config_store import ConfigStore
from chassis.core.models import SettingsConfig, RunConfig, normalize_pci_bus_id
from chassis.db.engine import Database
from chassis.db.repos.telemetry_repo import (
    GpuTelemetrySample,
    HostTelemetrySample,
    RollupResult,
    TelemetryRepository,
)
from chassis.hardware.probe import MIB, _decode_str, _load_default_nvml, _safe_nvml_call


@dataclass
class VramDriftAlert:
    config_id: str
    pool: str
    gpu_uuid: str
    observed_peak_mib: int
    live_vram_mib: int
    excess_pct: float


@dataclass
class TelemetrySnapshot:
    host: HostTelemetrySample
    gpus: list[GpuTelemetrySample]
    vram_drift_alerts: list[VramDriftAlert] = field(default_factory=list)


TickCallback = Callable[[TelemetrySnapshot], Awaitable[None]]


def detect_vram_drift(
    config: RunConfig,
    gpu_samples: list[GpuTelemetrySample],
    *,
    threshold_pct: float = 10.0,
    process_vram_by_uuid: dict[str, int] | None = None,
    active_configs_on_gpu: list[RunConfig] | None = None,
) -> list[VramDriftAlert]:
    """Compare live GPU/process VRAM usage against a calibrated config's observed_peak_mib."""
    if config.status != "ready" or not config.placement.observed_peak_mib:
        return []

    sample_by_uuid = {g.gpu_uuid: g for g in gpu_samples}
    alerts: list[VramDriftAlert] = []
    for binding in config.placement.gpus:
        sample = sample_by_uuid.get(binding.gpu_uuid)
        baseline = config.placement.observed_peak_mib.get(binding.pool)
        if sample is None or not baseline or baseline <= 0:
            continue

        effective_baseline = baseline
        live_vram_mib = sample.vram_used_mib
        if process_vram_by_uuid is not None and binding.gpu_uuid in process_vram_by_uuid:
            live_vram_mib = process_vram_by_uuid[binding.gpu_uuid]
        # Both device-level VRAM and aggregate per-GPU compute process VRAM reflect ALL active configs
        # co-loaded on this GPU, so sum calibrated baselines across co-loaded configs to prevent false drift alerts.
        if active_configs_on_gpu is not None:
            shared_total = 0
            shared_count = 0
            for other in active_configs_on_gpu:
                if other.status != "ready" or not other.placement.observed_peak_mib:
                    continue
                for other_binding in other.placement.gpus:
                    if other_binding.gpu_uuid == binding.gpu_uuid:
                        other_base = other.placement.observed_peak_mib.get(other_binding.pool)
                        if other_base and other_base > 0:
                            shared_total += other_base
                            shared_count += 1
            if shared_count > 1:
                effective_baseline = shared_total

        limit = effective_baseline * (1.0 + threshold_pct / 100.0)
        if live_vram_mib > limit:
            excess_pct = round(((live_vram_mib - effective_baseline) / effective_baseline) * 100.0, 2)
            alerts.append(
                VramDriftAlert(
                    config_id=config.config_id,
                    pool=binding.pool,
                    gpu_uuid=binding.gpu_uuid,
                    observed_peak_mib=effective_baseline,
                    live_vram_mib=live_vram_mib,
                    excess_pct=excess_pct,
                )
            )
    return alerts


class TelemetryCollector:
    """Polls host + N-GPU telemetry at 1 Hz, persists to SQLite WAL, and runs 48h rollups."""

    def __init__(
        self,
        db: Database,
        settings: SettingsConfig | None = None,
        *,
        nvml_backend: Any | None = None,
        config_store: ConfigStore | None = None,
        settings_provider: Callable[[], SettingsConfig] | None = None,
        active_config_ids_provider: Callable[[], set[str]] | None = None,
        on_tick: TickCallback | None = None,
        interval_s: float = 1.0,
        rollup_interval_s: float = 900.0,
        retention_hours: int = 48,
    ) -> None:
        self.db = db
        self.repo = TelemetryRepository(db)
        self.settings = settings or SettingsConfig()
        self.settings_provider = settings_provider
        self._nvml_override = nvml_backend
        self._nvml: Any | None = None
        self._nvml_initialized = False
        self.config_store = config_store
        self._configs_cache: list[RunConfig] | None = None
        self.active_config_ids_provider = active_config_ids_provider
        self.on_tick = on_tick
        self.interval_s = interval_s
        self.rollup_interval_s = rollup_interval_s
        self.retention_hours = retention_hours

        self._stop_event = asyncio.Event()
        self._sample_task: asyncio.Task[None] | None = None
        self._rollup_task: asyncio.Task[None] | None = None
        self._last_process_vram_by_uuid: dict[str, int] = {}
        self.latest_snapshot: TelemetrySnapshot | None = None

    def _ensure_nvml(self) -> Any | None:
        if self._nvml_initialized:
            return self._nvml
        nvml = self._nvml_override if self._nvml_override is not None else _load_default_nvml()
        if nvml is None:
            return None
        try:
            nvml.nvmlInit()
            self._nvml = nvml
            self._nvml_initialized = True
            return nvml
        except Exception:
            return None

    def shutdown_nvml(self) -> None:
        if self._nvml_initialized and self._nvml is not None:
            _safe_nvml_call(self._nvml.nvmlShutdown)
            self._nvml_initialized = False

    def _poll_host(self, ts: int) -> HostTelemetrySample:
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_pct = float(psutil.cpu_percent(interval=None))
        return HostTelemetrySample(
            ts=ts,
            ram_total_mib=int(vm.total // MIB),
            ram_used_mib=int(vm.used // MIB),
            ram_available_mib=int(vm.available // MIB),
            swap_used_mib=int(swap.used // MIB),
            cpu_pct=cpu_pct,
        )

    def _poll_gpus(self, ts: int) -> list[GpuTelemetrySample]:
        nvml = self._ensure_nvml()
        if nvml is None:
            return []

        samples: list[GpuTelemetrySample] = []
        proc_vram_by_uuid: dict[str, int] = {}
        count = int(_safe_nvml_call(nvml.nvmlDeviceGetCount, default=0) or 0)
        temp_gpu = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
        clock_sm = getattr(nvml, "NVML_CLOCK_SM", 1)
        clock_mem = getattr(nvml, "NVML_CLOCK_MEM", 2)

        for idx in range(count):
            handle = _safe_nvml_call(nvml.nvmlDeviceGetHandleByIndex, idx)
            if handle is None:
                continue

            uuid = _decode_str(
                _safe_nvml_call(nvml.nvmlDeviceGetUUID, handle, default=f"GPU-unknown-{idx}")
            )
            pci_info = _safe_nvml_call(nvml.nvmlDeviceGetPciInfo, handle)
            raw_pci = (
                getattr(pci_info, "busId", f"0000:{idx:02x}:00.0")
                if pci_info is not None
                else f"0000:{idx:02x}:00.0"
            )
            pci_bus_id = normalize_pci_bus_id(raw_pci)

            mem = _safe_nvml_call(nvml.nvmlDeviceGetMemoryInfo, handle)
            vram_used_mib = int(mem.used // MIB) if mem is not None else 0
            vram_total_mib = int(mem.total // MIB) if mem is not None else 0

            bar1 = _safe_nvml_call(nvml.nvmlDeviceGetBAR1MemoryInfo, handle)
            bar1_used_mib = (
                int(bar1.bar1Used // MIB)
                if bar1 is not None and getattr(bar1, "bar1Used", None) is not None
                else None
            )

            temp_c = _safe_nvml_call(nvml.nvmlDeviceGetTemperature, handle, temp_gpu)
            fan_pct = _safe_nvml_call(nvml.nvmlDeviceGetFanSpeed, handle)
            power_mw = _safe_nvml_call(nvml.nvmlDeviceGetPowerUsage, handle)
            power_lim_mw = _safe_nvml_call(nvml.nvmlDeviceGetEnforcedPowerLimit, handle)
            sm_clock = _safe_nvml_call(nvml.nvmlDeviceGetClockInfo, handle, clock_sm)
            mem_clock = _safe_nvml_call(nvml.nvmlDeviceGetClockInfo, handle, clock_mem)
            pcie_gen = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
            pcie_width = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkWidth, handle)
            throttle_mask = _safe_nvml_call(
                nvml.nvmlDeviceGetCurrentClocksThrottleReasons, handle, default=0
            )
            util_fn = getattr(nvml, "nvmlDeviceGetUtilizationRates", None)
            util = _safe_nvml_call(util_fn, handle) if util_fn is not None else None
            gpu_util_raw = getattr(util, "gpu", None) if util is not None else None
            mem_util_raw = getattr(util, "memory", None) if util is not None else None

            compute_fn = getattr(nvml, "nvmlDeviceGetComputeRunningProcesses", None)
            if compute_fn is not None:
                procs = _safe_nvml_call(compute_fn, handle, default=None)
                if procs:
                    total_bytes = 0
                    for proc in procs:
                        used_b = getattr(proc, "usedGpuMemory", None)
                        if isinstance(used_b, int) and used_b > 0:
                            total_bytes += used_b
                    if total_bytes > 0:
                        proc_vram_by_uuid[uuid] = int(total_bytes // MIB)

            samples.append(
                GpuTelemetrySample(
                    ts=ts,
                    gpu_uuid=uuid,
                    pci_bus_id=pci_bus_id,
                    vram_used_mib=vram_used_mib,
                    vram_total_mib=vram_total_mib,
                    bar1_used_mib=bar1_used_mib,
                    temp_c=int(temp_c) if temp_c is not None else None,
                    fan_pct=int(fan_pct) if fan_pct is not None else None,
                    power_w=round(float(power_mw) / 1000.0, 2) if power_mw is not None else None,
                    power_limit_w=(
                        round(float(power_lim_mw) / 1000.0, 2)
                        if power_lim_mw is not None
                        else None
                    ),
                    sm_clock_mhz=int(sm_clock) if sm_clock is not None else None,
                    mem_clock_mhz=int(mem_clock) if mem_clock is not None else None,
                    pcie_gen=int(pcie_gen) if pcie_gen is not None else None,
                    pcie_width=int(pcie_width) if pcie_width is not None else None,
                    throttle_mask=int(throttle_mask or 0),
                    gpu_util_pct=max(0, min(100, int(gpu_util_raw))) if gpu_util_raw is not None else None,
                    mem_util_pct=max(0, min(100, int(mem_util_raw))) if mem_util_raw is not None else None,
                )
            )
        self._last_process_vram_by_uuid = proc_vram_by_uuid
        return samples

    def invalidate_configs_cache(self) -> None:
        """Clear cached config definitions so the next tick reloads from disk."""
        self._configs_cache = None

    def _get_configs(self) -> list[RunConfig]:
        if self.config_store is None:
            return []
        if self._configs_cache is None:
            self._configs_cache = self.config_store.list_configs()
        return self._configs_cache

    def _current_settings(self) -> SettingsConfig:
        if self.settings_provider is not None:
            with contextlib.suppress(Exception):
                return self.settings_provider()
        if self.config_store is not None and self.config_store.workspace.settings_json.exists():
            with contextlib.suppress(Exception):
                return self.config_store.load_settings()
        return self.settings

    def _poll_tick(self, ts: int) -> tuple[HostTelemetrySample, list[GpuTelemetrySample]]:
        return self._poll_host(ts), self._poll_gpus(ts)

    async def sample_once(self, *, now_ts: int | None = None) -> TelemetrySnapshot:
        """Collect one host + N-GPU sample, persist to SQLite WAL, and evaluate VRAM drift."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        host, gpus = await asyncio.to_thread(self._poll_tick, ts)
        await self.repo.insert_tick(host, gpus)

        alerts: list[VramDriftAlert] = []
        if self.config_store is not None and self.active_config_ids_provider is not None:
            active_ids = self.active_config_ids_provider()
            if active_ids:
                current_settings = await asyncio.to_thread(self._current_settings)
                configs = await asyncio.to_thread(self._get_configs)
                active_configs = [config for config in configs if config.config_id in active_ids]
                proc_vram = self._last_process_vram_by_uuid or None
                for config in active_configs:
                    alerts.extend(
                        detect_vram_drift(
                            config,
                            gpus,
                            threshold_pct=current_settings.vram_drift_threshold_pct,
                            process_vram_by_uuid=proc_vram,
                            active_configs_on_gpu=active_configs,
                        )
                    )

        snapshot = TelemetrySnapshot(host=host, gpus=gpus, vram_drift_alerts=alerts)
        self.latest_snapshot = snapshot
        if self.on_tick is not None:
            await self.on_tick(snapshot)
        return snapshot

    async def run_rollup_once(self, *, now_ts: int | None = None) -> RollupResult:
        return await self.repo.rollup_and_prune(
            now_ts=now_ts,
            retention_hours=self.retention_hours,
        )

    async def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            with contextlib.suppress(Exception):
                await self.sample_once()
            elapsed = time.monotonic() - started
            wait_s = max(0.05, self.interval_s - elapsed)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=wait_s)

    async def _rollup_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.rollup_interval_s)
            except TimeoutError:
                with contextlib.suppress(Exception):
                    await self.run_rollup_once()

    def start(self) -> None:
        """Start background 1 Hz sampling and periodic rollup tasks."""
        self._stop_event.clear()
        if self._sample_task is None or self._sample_task.done():
            self._sample_task = asyncio.create_task(self._sample_loop(), name="chassis-telemetry")
        if self._rollup_task is None or self._rollup_task.done():
            self._rollup_task = asyncio.create_task(
                self._rollup_loop(), name="chassis-telemetry-rollup"
            )

    async def stop(self) -> None:
        """Stop background tasks and release NVML."""
        self._stop_event.set()
        tasks = [t for t in (self._sample_task, self._rollup_task) if t is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._sample_task = None
        self._rollup_task = None
        self.shutdown_nvml()
