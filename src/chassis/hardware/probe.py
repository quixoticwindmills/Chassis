"""N-GPU hardware discovery via pynvml, PCIe/P2P probing, and host RAM inspection."""

from __future__ import annotations

import platform
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    P2PLink,
    SettingsConfig,
    normalize_pci_bus_id,
)

MIB = 1024 * 1024

# NVML P2P capability index constants (match pynvml definitions)
NVML_P2P_CAPS_INDEX_READ = 0
NVML_P2P_CAPS_INDEX_WRITE = 1
NVML_P2P_CAPS_INDEX_NVLINK = 2
NVML_P2P_CAPS_INDEX_ATOMICS = 3
NVML_P2P_STATUS_OK = 0


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def _safe_nvml_call(fn: Callable[..., Any], *args: Any, default: Any = None) -> Any:
    try:
        return fn(*args)
    except Exception:
        return default


def _detect_linux_zram_mib(proc_swaps_path: Path = Path("/proc/swaps")) -> int:
    """Return total zram swap size in MiB on Linux (0 on other OSes or if unreadable)."""
    if not proc_swaps_path.exists():
        return 0
    total_kib = 0
    try:
        lines = proc_swaps_path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 3 and "zram" in parts[0].lower():
                total_kib += int(parts[2])
    except Exception:
        return 0
    return total_kib // 1024


def probe_host_memory(
    *,
    ram_reserve_mib: int = 4096,
    proc_swaps_path: Path = Path("/proc/swaps"),
) -> HostMemoryInfo:
    """Measure physical host RAM (strictly excluding swap/zram) and swap/zram totals."""
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    ram_total_mib = int(vm.total // MIB)
    ram_available_mib = int(vm.available // MIB)
    swap_total_mib = int(swap.total // MIB)
    zram_total_mib = _detect_linux_zram_mib(proc_swaps_path)
    ram_usable_mib = max(0, ram_total_mib - int(ram_reserve_mib))
    return HostMemoryInfo(
        ram_total_mib=ram_total_mib,
        ram_usable_mib=ram_usable_mib,
        ram_available_mib=ram_available_mib,
        swap_total_mib=swap_total_mib,
        zram_total_mib=zram_total_mib,
    )


def _load_default_nvml() -> Any | None:
    try:
        import pynvml  # type: ignore[import-untyped]

        return pynvml
    except Exception:
        return None


def _format_cuda_version(raw_version: int | None) -> str | None:
    if raw_version is None or raw_version <= 0:
        return None
    major = raw_version // 1000
    minor = (raw_version % 1000) // 10
    return f"{major}.{minor}"


def probe_hardware(
    settings: SettingsConfig | None = None,
    *,
    nvml_backend: Any | None = None,
    host_memory_reader: Callable[[], HostMemoryInfo] | None = None,
) -> HardwareProfile:
    """Discover host OS, physical RAM, 0..N NVIDIA GPUs, display attachment, and P2P links."""
    cfg = settings or SettingsConfig()
    host_memory = (
        host_memory_reader()
        if host_memory_reader is not None
        else probe_host_memory(ram_reserve_mib=cfg.host_ram_reserve_mib)
    )

    nvml = nvml_backend if nvml_backend is not None else _load_default_nvml()
    gpus: list[GpuInfo] = []
    p2p_links: list[P2PLink] = []
    driver_version: str | None = None
    cuda_version: str | None = None

    if nvml is not None:
        initialized = False
        try:
            nvml.nvmlInit()
            initialized = True

            raw_driver = _safe_nvml_call(nvml.nvmlSystemGetDriverVersion)
            if raw_driver is not None:
                driver_version = _decode_str(raw_driver)

            raw_cuda = _safe_nvml_call(nvml.nvmlSystemGetCudaDriverVersion_v2)
            cuda_version = _format_cuda_version(raw_cuda)

            count = int(_safe_nvml_call(nvml.nvmlDeviceGetCount, default=0) or 0)
            handles: list[Any] = []

            for idx in range(count):
                handle = nvml.nvmlDeviceGetHandleByIndex(idx)
                handles.append(handle)

                name = _decode_str(_safe_nvml_call(nvml.nvmlDeviceGetName, handle, default=f"GPU {idx}"))
                uuid = _decode_str(_safe_nvml_call(nvml.nvmlDeviceGetUUID, handle, default=f"GPU-unknown-{idx}"))
                pci_info = _safe_nvml_call(nvml.nvmlDeviceGetPciInfo, handle)
                raw_pci = getattr(pci_info, "busId", f"0000:{idx:02x}:00.0") if pci_info else f"0000:{idx:02x}:00.0"
                pci_bus_id = normalize_pci_bus_id(raw_pci)

                cc = _safe_nvml_call(nvml.nvmlDeviceGetCudaComputeCapability, handle, default=(0, 0))
                sm_major, sm_minor = int(cc[0]), int(cc[1])
                sm_arch = f"sm_{sm_major}{sm_minor}"

                mem_info = _safe_nvml_call(nvml.nvmlDeviceGetMemoryInfo, handle)
                vram_total_mib = int(mem_info.total // MIB) if mem_info is not None else 0

                bar1_info = _safe_nvml_call(nvml.nvmlDeviceGetBAR1MemoryInfo, handle)
                bar1_total_mib = (
                    int(bar1_info.bar1Total // MIB)
                    if bar1_info is not None and getattr(bar1_info, "bar1Total", None) is not None
                    else None
                )

                disp_active = _safe_nvml_call(nvml.nvmlDeviceGetDisplayActive, handle, default=0)
                disp_mode = _safe_nvml_call(nvml.nvmlDeviceGetDisplayMode, handle, default=0)
                display_attached = bool(disp_active) or bool(disp_mode)
                headroom_mib = (
                    cfg.display_gpu_headroom_mib
                    if display_attached
                    else cfg.headless_gpu_headroom_mib
                )
                vram_usable_mib = max(0, vram_total_mib - headroom_mib)

                pcie_gen = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
                if pcie_gen is None:
                    pcie_gen = _safe_nvml_call(nvml.nvmlDeviceGetMaxPcieLinkGeneration, handle)
                pcie_width = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkWidth, handle)
                if pcie_width is None:
                    pcie_width = _safe_nvml_call(nvml.nvmlDeviceGetMaxPcieLinkWidth, handle)

                power_constraints = _safe_nvml_call(
                    nvml.nvmlDeviceGetPowerManagementLimitConstraints, handle
                )
                power_min_w: float | None = None
                power_max_w: float | None = None
                if power_constraints is not None and len(power_constraints) == 2:
                    power_min_w = round(float(power_constraints[0]) / 1000.0, 2)
                    power_max_w = round(float(power_constraints[1]) / 1000.0, 2)

                raw_default_mw = _safe_nvml_call(
                    nvml.nvmlDeviceGetPowerManagementDefaultLimit, handle
                )
                power_default_w = (
                    round(float(raw_default_mw) / 1000.0, 2)
                    if raw_default_mw is not None
                    else None
                )

                gpus.append(
                    GpuInfo(
                        index=idx,
                        pool=f"gpu{idx}",
                        name=name,
                        gpu_uuid=uuid,
                        pci_bus_id=pci_bus_id,
                        sm_major=sm_major,
                        sm_minor=sm_minor,
                        sm_arch=sm_arch,
                        vram_total_mib=vram_total_mib,
                        vram_usable_mib=vram_usable_mib,
                        display_attached=display_attached,
                        reserved_headroom_mib=headroom_mib,
                        pcie_gen=int(pcie_gen) if pcie_gen is not None else None,
                        pcie_width=int(pcie_width) if pcie_width is not None else None,
                        power_min_w=power_min_w,
                        power_max_w=power_max_w,
                        power_default_w=power_default_w,
                        bar1_total_mib=bar1_total_mib,
                    )
                )

            # Probe pairwise P2P BAR1 accessibility
            caps_read = getattr(nvml, "NVML_P2P_CAPS_INDEX_READ", NVML_P2P_CAPS_INDEX_READ)
            caps_write = getattr(nvml, "NVML_P2P_CAPS_INDEX_WRITE", NVML_P2P_CAPS_INDEX_WRITE)
            caps_atomics = getattr(nvml, "NVML_P2P_CAPS_INDEX_ATOMICS", NVML_P2P_CAPS_INDEX_ATOMICS)
            status_ok = getattr(nvml, "NVML_P2P_STATUS_OK", NVML_P2P_STATUS_OK)

            for i in range(len(handles)):
                for j in range(i + 1, len(handles)):
                    read_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_read
                    )
                    write_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_write
                    )
                    atomics_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_atomics
                    )
                    read_ok = read_st == status_ok
                    write_ok = write_st == status_ok
                    atomics_ok = atomics_st == status_ok
                    if read_st is None and write_st is None:
                        link_status = "error"
                    elif read_ok and write_ok:
                        link_status = "ok"
                    else:
                        link_status = "unsupported"
                    p2p_links.append(
                        P2PLink(
                            src_gpu_uuid=gpus[i].gpu_uuid,
                            dst_gpu_uuid=gpus[j].gpu_uuid,
                            src_pci_bus_id=gpus[i].pci_bus_id,
                            dst_pci_bus_id=gpus[j].pci_bus_id,
                            p2p_read_supported=read_ok,
                            p2p_write_supported=write_ok,
                            p2p_atomic_supported=atomics_ok,
                            status=link_status,
                        )
                    )
        except Exception:
            # No working NVIDIA driver/library present; return CPU-only profile gracefully
            pass
        finally:
            if initialized:
                _safe_nvml_call(nvml.nvmlShutdown)

    p2p_ready = bool(p2p_links) and all(link.status == "ok" for link in p2p_links)

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        driver_version=driver_version,
        cuda_version=cuda_version,
        gpus=gpus,
        p2p_links=p2p_links,
        p2p_ready=p2p_ready,
        host_memory=host_memory,
    )
