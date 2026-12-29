"""Deterministic FakeNVML backend for CPU-only CI and hardware-drift simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

MIB = 1024 * 1024


@dataclass
class FakeRunningProcess:
    pid: int
    usedGpuMemory: int


@dataclass
class FakeGpuState:
    name: str
    uuid: str
    pci_bus_id: str
    sm_major: int = 8
    sm_minor: int = 6
    vram_total_mib: int = 24576
    vram_used_mib: int = 1024
    bar1_total_mib: int = 32768
    bar1_used_mib: int = 256
    display_active: int = 0
    display_mode: int = 0
    pcie_gen: int = 4
    pcie_width: int = 16
    pcie_curr_gen: int | None = None
    pcie_curr_width: int | None = None
    power_min_w: float = 100.0
    power_max_w: float = 350.0
    power_default_w: float = 350.0
    power_limit_w: float = 350.0
    power_usage_w: float = 45.0
    temp_c: int = 38
    fan_pct: int = 30
    sm_clock_mhz: int = 1695
    mem_clock_mhz: int = 9751
    mem_max_clock_mhz: int = 9751
    memory_bus_width_bits: int = 384
    persistence_mode: int = 1
    throttle_mask: int = 0
    gpu_util_pct: int = 0
    mem_util_pct: int = 0
    compute_procs: list[FakeRunningProcess] = field(default_factory=list)
    graphics_procs: list[FakeRunningProcess] = field(default_factory=list)


class FakeNVML:
    """Drop-in mock of pynvml supporting N-GPU rigs, P2P links, telemetry, and process barriers."""

    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_P2P_CAPS_INDEX_READ = 0
    NVML_P2P_CAPS_INDEX_WRITE = 1
    NVML_P2P_CAPS_INDEX_NVLINK = 2
    NVML_P2P_CAPS_INDEX_ATOMICS = 3
    NVML_P2P_STATUS_OK = 0
    NVML_P2P_STATUS_NOT_SUPPORTED = 5

    def __init__(
        self,
        gpus: list[FakeGpuState],
        *,
        driver_version: str = "570.124.04",
        cuda_driver_version: int = 12080,
        p2p_ok: bool = True,
        nvlink_ok: bool = False,
        topology_level: int = 30,
        p2p_overrides: dict[tuple[int, int], tuple[int, int, int]] | None = None,
    ) -> None:
        self.gpus = gpus
        self.driver_version = driver_version
        self.cuda_driver_version = cuda_driver_version
        self.p2p_ok = p2p_ok
        self.nvlink_ok = nvlink_ok
        self.topology_level = topology_level
        self.p2p_overrides = p2p_overrides or {}
        self.init_count = 0
        self.shutdown_count = 0

    def nvmlInit(self) -> None:
        self.init_count += 1

    def nvmlShutdown(self) -> None:
        self.shutdown_count += 1

    def nvmlSystemGetDriverVersion(self) -> str:
        return self.driver_version

    def nvmlSystemGetCudaDriverVersion_v2(self) -> int:
        return self.cuda_driver_version

    def nvmlDeviceGetCount(self) -> int:
        return len(self.gpus)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        if index < 0 or index >= len(self.gpus):
            raise IndexError(f"GPU index {index} out of range")
        return index

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> int:
        for idx, gpu in enumerate(self.gpus):
            if gpu.uuid == uuid:
                return idx
        raise ValueError(f"GPU UUID {uuid} not found")

    def nvmlDeviceGetName(self, handle: int) -> str:
        return self.gpus[handle].name

    def nvmlDeviceGetUUID(self, handle: int) -> str:
        return self.gpus[handle].uuid

    def nvmlDeviceGetPciInfo(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(busId=self.gpus[handle].pci_bus_id.encode("utf-8"))

    def nvmlDeviceGetCudaComputeCapability(self, handle: int) -> tuple[int, int]:
        g = self.gpus[handle]
        return (g.sm_major, g.sm_minor)

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> SimpleNamespace:
        g = self.gpus[handle]
        total = g.vram_total_mib * MIB
        used = g.vram_used_mib * MIB
        return SimpleNamespace(total=total, used=used, free=max(0, total - used))

    def nvmlDeviceGetBAR1MemoryInfo(self, handle: int) -> SimpleNamespace:
        g = self.gpus[handle]
        total = g.bar1_total_mib * MIB
        used = g.bar1_used_mib * MIB
        return SimpleNamespace(bar1Total=total, bar1Used=used, bar1Free=max(0, total - used))

    def nvmlDeviceGetDisplayActive(self, handle: int) -> int:
        return self.gpus[handle].display_active

    def nvmlDeviceGetDisplayMode(self, handle: int) -> int:
        return self.gpus[handle].display_mode

    def nvmlDeviceGetCurrPcieLinkGeneration(self, handle: int) -> int:
        g = self.gpus[handle]
        return g.pcie_curr_gen if g.pcie_curr_gen is not None else g.pcie_gen

    def nvmlDeviceGetMaxPcieLinkGeneration(self, handle: int) -> int:
        return self.gpus[handle].pcie_gen

    def nvmlDeviceGetCurrPcieLinkWidth(self, handle: int) -> int:
        g = self.gpus[handle]
        return g.pcie_curr_width if g.pcie_curr_width is not None else g.pcie_width

    def nvmlDeviceGetMaxPcieLinkWidth(self, handle: int) -> int:
        return self.gpus[handle].pcie_width

    def nvmlDeviceGetPersistenceMode(self, handle: int) -> int:
        return self.gpus[handle].persistence_mode

    def nvmlDeviceGetMemoryBusWidth(self, handle: int) -> int:
        return self.gpus[handle].memory_bus_width_bits

    def nvmlDeviceGetMaxClockInfo(self, handle: int, clock_type: int) -> int:
        g = self.gpus[handle]
        if clock_type == self.NVML_CLOCK_MEM:
            return g.mem_max_clock_mhz
        return g.sm_clock_mhz

    def nvmlDeviceGetTopologyCommonAncestor(self, _handle1: int, _handle2: int) -> int:
        return self.topology_level

    def nvmlDeviceGetPowerManagementLimitConstraints(self, handle: int) -> tuple[int, int]:
        g = self.gpus[handle]
        return (int(g.power_min_w * 1000), int(g.power_max_w * 1000))

    def nvmlDeviceGetPowerManagementDefaultLimit(self, handle: int) -> int:
        return int(self.gpus[handle].power_default_w * 1000)

    def nvmlDeviceGetEnforcedPowerLimit(self, handle: int) -> int:
        return int(self.gpus[handle].power_limit_w * 1000)

    def nvmlDeviceGetPowerUsage(self, handle: int) -> int:
        return int(self.gpus[handle].power_usage_w * 1000)

    def nvmlDeviceGetTemperature(self, handle: int, _sensor: int) -> int:
        return self.gpus[handle].temp_c

    def nvmlDeviceGetFanSpeed(self, handle: int) -> int:
        return self.gpus[handle].fan_pct

    def nvmlDeviceGetClockInfo(self, handle: int, clock_type: int) -> int:
        g = self.gpus[handle]
        if clock_type == self.NVML_CLOCK_MEM:
            return g.mem_clock_mhz
        return g.sm_clock_mhz

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, handle: int) -> int:
        return self.gpus[handle].throttle_mask

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> SimpleNamespace:
        g = self.gpus[handle]
        return SimpleNamespace(gpu=g.gpu_util_pct, memory=g.mem_util_pct)

    def nvmlDeviceGetP2PStatus(self, handle1: int, handle2: int, caps_index: int) -> int:
        if caps_index == self.NVML_P2P_CAPS_INDEX_NVLINK:
            return self.NVML_P2P_STATUS_OK if self.nvlink_ok else self.NVML_P2P_STATUS_NOT_SUPPORTED
        key = (min(handle1, handle2), max(handle1, handle2))
        if key in self.p2p_overrides:
            read_st, write_st, atomic_st = self.p2p_overrides[key]
            if caps_index == self.NVML_P2P_CAPS_INDEX_READ:
                return read_st
            if caps_index == self.NVML_P2P_CAPS_INDEX_WRITE:
                return write_st
            return atomic_st
        return self.NVML_P2P_STATUS_OK if self.p2p_ok else self.NVML_P2P_STATUS_NOT_SUPPORTED

    def nvmlDeviceGetComputeRunningProcesses(self, handle: int) -> list[FakeRunningProcess]:
        return list(self.gpus[handle].compute_procs)

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle: int) -> list[FakeRunningProcess]:
        return list(self.gpus[handle].graphics_procs)


def make_single_3090_nvml(*, display_attached: bool = True) -> FakeNVML:
    return FakeNVML(
        gpus=[
            FakeGpuState(
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-11111111-2222-3333-4444-555555555555",
                pci_bus_id="00000000:01:00.0",
                sm_major=8,
                sm_minor=6,
                vram_total_mib=24576,
                vram_used_mib=1536,
                display_active=1 if display_attached else 0,
                power_min_w=100.0,
                power_max_w=350.0,
                power_default_w=350.0,
                power_limit_w=300.0,
                power_usage_w=88.5,
                temp_c=52,
            )
        ],
        driver_version="570.124.04",
        cuda_driver_version=12080,
    )


def make_heterogeneous_dual_nvml(*, p2p_ok: bool = True) -> FakeNVML:
    return FakeNVML(
        gpus=[
            FakeGpuState(
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-aaaa1111-2222-3333-4444-555555555555",
                pci_bus_id="00000000:01:00.0",
                sm_major=8,
                sm_minor=6,
                vram_total_mib=24576,
                vram_used_mib=2048,
                display_active=1,
                power_min_w=100.0,
                power_max_w=350.0,
                power_default_w=350.0,
                power_limit_w=350.0,
                power_usage_w=65.0,
                temp_c=48,
            ),
            FakeGpuState(
                name="NVIDIA GeForce RTX 5090",
                uuid="GPU-bbbb1111-2222-3333-4444-555555555555",
                pci_bus_id="00000000:0A:00.0",
                sm_major=12,
                sm_minor=0,
                vram_total_mib=32768,
                vram_used_mib=512,
                display_active=0,
                pcie_gen=5,
                pcie_width=16,
                power_min_w=150.0,
                power_max_w=575.0,
                power_default_w=575.0,
                power_limit_w=575.0,
                power_usage_w=35.0,
                temp_c=36,
            ),
        ],
        driver_version="575.51.02",
        cuda_driver_version=13000,
        p2p_ok=p2p_ok,
    )
