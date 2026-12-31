"""N-GPU hardware discovery via pynvml, PCIe/P2P/NVLink probing, CPU/SIMD, and runtime readiness."""

from __future__ import annotations

import contextlib
import ctypes.util
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from chassis.core.models import (
    CpuInfo,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    P2PLink,
    RuntimeReadiness,
    SettingsConfig,
    normalize_pci_bus_id,
)

MIB = 1024 * 1024

KERNEL_P2P_UNLOCK_URL = "https://github.com/tinygrad/open-gpu-kernel-modules"
REBAR_GUIDE_URL = "https://www.nvidia.com/en-us/geforce/news/geforce-rtx-30-series-resizable-bar-support/"
UV_INSTALL_URL = "https://docs.astral.sh/uv/getting-started/installation/"

_NVCC_VER_RE = re.compile(r"release\s+(\d+\.\d+)", re.IGNORECASE)

# NVML P2P capability index constants (match pynvml definitions)
NVML_P2P_CAPS_INDEX_READ = 0
NVML_P2P_CAPS_INDEX_WRITE = 1
NVML_P2P_CAPS_INDEX_NVLINK = 2
NVML_P2P_CAPS_INDEX_ATOMICS = 3
NVML_P2P_STATUS_OK = 0
NVML_CLOCK_MEM = 2

# NVML topology level constants (nvmlGpuTopologyLevel_t)
_NVML_TOPOLOGY_LEVELS: dict[int, str] = {
    0: "internal",
    10: "pix",   # single PCIe bridge
    20: "pxb",   # multiple PCIe bridges
    30: "phb",   # PCIe host bridge
    40: "node",  # same NUMA node
    50: "sys",   # cross-NUMA / system interconnect
}

# Normalized SIMD flags relevant to local LLM CPU/MoE execution
_TRACKED_SIMD_FLAGS: tuple[str, ...] = (
    "avx2",
    "fma",
    "f16c",
    "avx512f",
    "avx512_vnni",
    "avx512_bf16",
    "amx_bf16",
    "amx_int8",
    "neon",
)


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def _safe_nvml_call(fn: Callable[..., Any], *args: Any, default: Any = None) -> Any:
    try:
        return fn(*args)
    except Exception:
        return default


def _normalize_nvml_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool):
        return fallback
    if isinstance(value, int):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return _normalize_nvml_int(value[0], fallback)
    return fallback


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


def _count_linux_numa_nodes(node_online_path: Path = Path("/sys/devices/system/node/online")) -> int:
    """Parse `/sys/devices/system/node/online` (e.g. `0`, `0-1`, `0,2`) into node count."""
    if not node_online_path.exists():
        return 1
    try:
        raw = node_online_path.read_text(encoding="utf-8").strip()
        if not raw:
            return 1
        count = 0
        for part in raw.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                count += max(0, int(hi) - int(lo) + 1)
            elif part:
                int(part)
                count += 1
        return max(1, count)
    except Exception:
        return 1


def _read_gpu_numa_node(pci_bus_id: str, sys_pci_root: Path = Path("/sys/bus/pci/devices")) -> int | None:
    """Read Linux PCIe device NUMA node affinity (`-1` means unassigned / single-node)."""
    node_file = sys_pci_root / pci_bus_id / "numa_node"
    if not node_file.exists():
        return None
    try:
        val = int(node_file.read_text(encoding="utf-8").strip())
        return val if val >= 0 else None
    except Exception:
        return None


def probe_cpu(
    *,
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    numa_online_path: Path = Path("/sys/devices/system/node/online"),
) -> CpuInfo:
    """Discover CPU model, physical/logical core counts, SIMD ISA flags, and NUMA node count."""
    arch = platform.machine().lower() or "unknown"
    logical = int(psutil.cpu_count(logical=True) or 1)
    physical = int(psutil.cpu_count(logical=False) or logical)
    raw_proc = (platform.processor() or "").strip()
    model_name = "" if raw_proc.lower() in {"x86_64", "aarch64"} else raw_proc
    raw_flags: set[str] = set()

    if cpuinfo_path.exists():
        try:
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if not model_name and line.lower().startswith("model name") and ":" in line:
                    model_name = line.split(":", 1)[1].strip()
                elif line.lower().startswith(("flags", "features")) and ":" in line:
                    raw_flags.update(tok.strip().lower() for tok in line.split(":", 1)[1].split())
                    if model_name:
                        break
        except Exception:
            pass

    if arch in {"arm64", "aarch64"} and "neon" not in raw_flags:
        raw_flags.add("neon")

    simd_flags = [flag for flag in _TRACKED_SIMD_FLAGS if flag in raw_flags]
    numa_nodes = _count_linux_numa_nodes(numa_online_path) if platform.system() == "Linux" else 1
    # Leave 1 core for GPU dispatch/OS when >= 6 physical cores exist, otherwise use all physical cores
    recommended_threads = max(1, physical - 1) if physical >= 6 else max(1, physical)

    return CpuInfo(
        model_name=model_name,
        arch=arch,
        physical_cores=max(1, physical),
        logical_cores=max(1, logical),
        recommended_threads=recommended_threads,
        simd_flags=simd_flags,
        numa_nodes=numa_nodes,
    )


def _check_cublas_major(major: int) -> bool:
    """Check whether `libcublas.so.<major>` (Linux) or `cublas64_<major>.dll` (Windows) is resolvable."""
    sys_name = platform.system()
    if sys_name == "Windows":
        dll_name = f"cublas64_{major}.dll"
        if ctypes.util.find_library(f"cublas64_{major}"):
            return True
        for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
            if raw_dir and (Path(raw_dir) / dll_name).is_file():
                return True
        return False

    soname = f"libcublas.so.{major}"
    search_dirs: list[Path] = [Path(f"/usr/local/cuda-{major}/lib64")]
    for versioned in sorted(Path("/usr/local").glob(f"cuda-{major}*/lib64"), reverse=True):
        if versioned not in search_dirs:
            search_dirs.append(versioned)
    search_dirs.append(Path("/usr/local/cuda/lib64"))
    for versioned in sorted(Path("/usr/local").glob("cuda-*/lib64"), reverse=True):
        if versioned not in search_dirs:
            search_dirs.append(versioned)
    for lib_dir in (
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/lib64"),
    ):
        if lib_dir not in search_dirs:
            search_dirs.append(lib_dir)
    for env_dir in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if env_dir:
            search_dirs.insert(0, Path(env_dir))
    for directory in search_dirs:
        if (directory / soname).exists():
            return True
    try:
        proc = subprocess.run(
            ["ldconfig", "-p"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and soname in proc.stdout:
            return True
    except Exception:
        pass
    return False


def _detect_nvcc_version() -> str | None:
    """Detect installed CUDA Toolkit (`nvcc`) version if available on PATH or standard CUDA dirs."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for candidate in (
            Path("/usr/local/cuda/bin/nvcc"),
            Path("/usr/local/cuda-13/bin/nvcc"),
            Path("/usr/local/cuda-12/bin/nvcc"),
        ):
            if candidate.is_file():
                nvcc = str(candidate)
                break
    if not nvcc:
        return None
    try:
        proc = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            m = _NVCC_VER_RE.search(proc.stdout)
            if m:
                return m.group(1)
    except Exception:
        pass
    return None


def _detect_nvidia_kernel_module_type(
    proc_version_path: Path = Path("/proc/driver/nvidia/version"),
) -> str | None:
    """Detect whether the loaded Linux NVIDIA kernel module is open-source or proprietary."""
    if not proc_version_path.exists():
        return None
    try:
        text = proc_version_path.read_text(encoding="utf-8", errors="ignore").lower()
        if "open kernel module" in text or "open-gpu-kernel" in text:
            return "open"
        if "nvidia" in text:
            return "proprietary"
    except Exception:
        return None
    return "unknown"


def _parse_version_tuple(ver: str | None) -> tuple[int, ...]:
    if not ver:
        return ()
    parts: list[int] = []
    for seg in ver.split("."):
        digits = "".join(ch for ch in seg if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def build_readiness_warnings(
    *,
    os_name: str,
    driver_version: str | None,
    cuda_version: str | None,
    gpus: list[GpuInfo],
    cpu: CpuInfo | None,
    readiness: RuntimeReadiness,
) -> list[str]:
    """Synthesize concise, actionable hardware & runtime optimization warnings."""
    warnings: list[str] = []

    for gpu in gpus:
        if gpu.rebar_enabled is False:
            warnings.append(
                f"{gpu.pool.upper()} ({gpu.name}): Resizable BAR appears disabled "
                f"(BAR1={gpu.bar1_total_mib} MiB < VRAM={gpu.vram_total_mib} MiB); "
                "enable Above 4G Decoding + ReBAR in BIOS for faster P2P and host-mapped MoE/embedding transfers."
            )
        if gpu.pcie_width is not None and gpu.pcie_width <= 4:
            warnings.append(
                f"{gpu.pool.upper()} ({gpu.name}): PCIe link width is x{gpu.pcie_width} "
                f"(Gen{gpu.pcie_gen or '?'}); MoE RAM offload and multi-GPU transfers will be PCIe-bottlenecked."
            )
        if os_name == "Linux" and gpu.persistence_mode is False:
            warnings.append(
                f"{gpu.pool.upper()} ({gpu.name}): NVIDIA Persistence Mode is OFF; "
                "enable `nvidia-persistenced` or `nvidia-smi -pm 1` to avoid cold-start latency and power-cap resets."
            )

    if os_name == "Linux":
        if (
            not readiness.memlock_unlimited
            and readiness.memlock_limit_mib is not None
            and readiness.memlock_limit_mib < 1024
        ):
            warnings.append(
                f"Low Linux RLIMIT_MEMLOCK ({readiness.memlock_limit_mib} MiB): "
                "raise `memlock` in /etc/security/limits.conf so llamAmpere (--moe-ram-mib/--embd-host) "
                "and Basalt (resident-experts) can pin host RAM without falling back to slower mmap."
            )
        if readiness.glibc_version:
            gv = _parse_version_tuple(readiness.glibc_version)
            if gv and gv < (2, 38):
                warnings.append(
                    f"glibc {readiness.glibc_version} detected (< 2.38): prebuilt Basalt-Ampere Linux archives "
                    "require glibc >= 2.38 (build from source on Ubuntu 22.04; llamAmpere requires >= 2.35)."
                )

    if cpu is not None and cpu.arch in {"x86_64", "amd64"} and cpu.simd_flags and "avx2" not in cpu.simd_flags:
        warnings.append(
            "CPU lacks AVX2 SIMD support: Basalt / Basalt-Ampere require AVX2 and MoE CPU offload will be slow."
        )

    if gpus and cuda_version:
        cuda_major = _parse_version_tuple(cuda_version)
        if cuda_major and cuda_major[0] >= 13 and readiness.cublas_13_available is False:
            warnings.append(
                f"Driver supports CUDA {cuda_version} but CUDA 13 cuBLAS runtime (libcublas.so.13) was not found; "
                "Basalt / Basalt-Ampere require CUDA 13 cuBLAS at runtime."
            )

    if len(gpus) >= 2 and readiness.kernel_p2p_unlocked is False:
        warnings.append(
            f"Multi-GPU P2P BAR1 is locked/unavailable ({len(gpus)} GPUs detected): "
            f"install patched open kernel modules for P2P unlock ({KERNEL_P2P_UNLOCK_URL})."
        )

    if gpus and driver_version:
        drv_major = _parse_version_tuple(driver_version)
        if drv_major and drv_major[0] < 550:
            warnings.append(
                f"NVIDIA driver {driver_version} is older than R550; upgrade to R550+ for llamAmpere or R580+ for Basalt."
            )

    return warnings


def probe_runtime_readiness(
    *,
    os_name: str | None = None,
    driver_version: str | None = None,
    cuda_version: str | None = None,
    gpus: list[GpuInfo] | None = None,
    cpu: CpuInfo | None = None,
    p2p_ready: bool = False,
) -> RuntimeReadiness:
    """Probe OS ABI, CUDA cuBLAS/nvcc, kernel P2P unlock, build toolchain, memlock/shm, and isolation."""
    resolved_os = os_name or platform.system()
    gpu_list = gpus or []
    glibc_version: str | None = None
    kernel_module_type: str | None = None
    memlock_unlimited = False
    memlock_limit_mib: int | None = None
    dev_shm_mib: int | None = None
    bwrap_available = False
    systemd_user_available = False

    if resolved_os == "Linux":
        libc_name, libc_ver = platform.libc_ver()
        if libc_name.lower() == "glibc" and libc_ver:
            glibc_version = libc_ver

        kernel_module_type = _detect_nvidia_kernel_module_type()

        try:
            import resource

            soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            if soft == resource.RLIM_INFINITY or soft < 0:
                memlock_unlimited = True
            else:
                memlock_limit_mib = int(soft // MIB)
        except Exception:
            pass

        shm_path = Path("/dev/shm")
        if shm_path.is_dir():
            with contextlib.suppress(Exception):
                dev_shm_mib = int(shutil.disk_usage(shm_path).total // MIB)

        bwrap_available = shutil.which("bwrap") is not None
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
        systemd_user_available = bool(
            shutil.which("systemd-run")
            and xdg_runtime
            and (Path(xdg_runtime) / "bus").exists()
        )

    cublas_13 = _check_cublas_major(13)
    cublas_12 = _check_cublas_major(12)
    nvcc_version = _detect_nvcc_version()
    kernel_p2p_unlocked: bool | None = p2p_ready if len(gpu_list) >= 2 else None

    readiness = RuntimeReadiness(
        glibc_version=glibc_version,
        cublas_13_available=cublas_13,
        cublas_12_available=cublas_12,
        nvcc_version=nvcc_version,
        kernel_module_type=kernel_module_type,
        kernel_p2p_unlocked=kernel_p2p_unlocked,
        uv_available=shutil.which("uv") is not None,
        git_available=shutil.which("git") is not None,
        cmake_available=shutil.which("cmake") is not None,
        go_available=shutil.which("go") is not None,
        cargo_available=shutil.which("cargo") is not None,
        memlock_unlimited=memlock_unlimited,
        memlock_limit_mib=memlock_limit_mib,
        dev_shm_mib=dev_shm_mib,
        bwrap_available=bwrap_available,
        systemd_user_available=systemd_user_available,
    )
    readiness.warnings = build_readiness_warnings(
        os_name=resolved_os,
        driver_version=driver_version,
        cuda_version=cuda_version,
        gpus=gpu_list,
        cpu=cpu,
        readiness=readiness,
    )
    return readiness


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
    cpu_reader: Callable[[], CpuInfo] | None = None,
    readiness_reader: Callable[..., RuntimeReadiness] | None = None,
) -> HardwareProfile:
    """Discover host OS, CPU/SIMD, physical RAM, 0..N NVIDIA GPUs, P2P/NVLink, and runtime readiness."""
    cfg = settings or SettingsConfig()
    os_name = platform.system()
    host_memory = (
        host_memory_reader()
        if host_memory_reader is not None
        else probe_host_memory(ram_reserve_mib=cfg.host_ram_reserve_mib)
    )
    cpu = cpu_reader() if cpu_reader is not None else probe_cpu()

    nvml = nvml_backend if nvml_backend is not None else _load_default_nvml()
    gpus: list[GpuInfo] = []
    p2p_links: list[P2PLink] = []
    p2p_pairs: list[tuple[int, int]] = []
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
            clock_mem = getattr(nvml, "NVML_CLOCK_MEM", NVML_CLOCK_MEM)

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
                rebar_enabled: bool | None = (
                    bar1_total_mib >= vram_total_mib
                    if bar1_total_mib is not None and vram_total_mib > 0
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

                # Query MAX link capability first so idle ASPM (Gen 1) never misreports slot speed
                pcie_max_gen = _safe_nvml_call(nvml.nvmlDeviceGetMaxPcieLinkGeneration, handle)
                pcie_curr_gen = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
                pcie_gen = pcie_max_gen if pcie_max_gen is not None else pcie_curr_gen

                pcie_max_width = _safe_nvml_call(nvml.nvmlDeviceGetMaxPcieLinkWidth, handle)
                pcie_curr_width = _safe_nvml_call(nvml.nvmlDeviceGetCurrPcieLinkWidth, handle)
                pcie_width = pcie_max_width if pcie_max_width is not None else pcie_curr_width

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

                raw_pm = (
                    _safe_nvml_call(nvml.nvmlDeviceGetPersistenceMode, handle)
                    if hasattr(nvml, "nvmlDeviceGetPersistenceMode")
                    else None
                )
                persistence_mode = bool(raw_pm) if raw_pm is not None else None

                driver_model: str | None = None
                if hasattr(nvml, "nvmlDeviceGetDriverModel"):
                    dm = _safe_nvml_call(nvml.nvmlDeviceGetDriverModel, handle)
                    if isinstance(dm, (tuple, list)) and dm:
                        driver_model = "tcc" if int(dm[0]) == 1 else "wddm"
                    elif isinstance(dm, int):
                        driver_model = "tcc" if dm == 1 else "wddm"

                bus_width = (
                    _safe_nvml_call(nvml.nvmlDeviceGetMemoryBusWidth, handle)
                    if hasattr(nvml, "nvmlDeviceGetMemoryBusWidth")
                    else None
                )
                mem_max_clk = (
                    _safe_nvml_call(nvml.nvmlDeviceGetMaxClockInfo, handle, clock_mem)
                    if hasattr(nvml, "nvmlDeviceGetMaxClockInfo")
                    else None
                )
                numa_node = _read_gpu_numa_node(pci_bus_id) if os_name == "Linux" else None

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
                        pcie_curr_gen=int(pcie_curr_gen) if pcie_curr_gen is not None else None,
                        pcie_curr_width=int(pcie_curr_width) if pcie_curr_width is not None else None,
                        power_min_w=power_min_w,
                        power_max_w=power_max_w,
                        power_default_w=power_default_w,
                        bar1_total_mib=bar1_total_mib,
                        rebar_enabled=rebar_enabled,
                        persistence_mode=persistence_mode,
                        driver_model=driver_model,
                        numa_node=numa_node,
                        memory_bus_width_bits=int(bus_width) if bus_width is not None else None,
                        mem_max_clock_mhz=int(mem_max_clk) if mem_max_clk is not None else None,
                    )
                )

            # Probe pairwise P2P BAR1 + NVLink + PCIe topology ancestor
            caps_read = _normalize_nvml_int(
                getattr(nvml, "NVML_P2P_CAPS_INDEX_READ", NVML_P2P_CAPS_INDEX_READ),
                NVML_P2P_CAPS_INDEX_READ,
            )
            caps_write = _normalize_nvml_int(
                getattr(nvml, "NVML_P2P_CAPS_INDEX_WRITE", NVML_P2P_CAPS_INDEX_WRITE),
                NVML_P2P_CAPS_INDEX_WRITE,
            )
            caps_nvlink = _normalize_nvml_int(
                getattr(nvml, "NVML_P2P_CAPS_INDEX_NVLINK", NVML_P2P_CAPS_INDEX_NVLINK),
                NVML_P2P_CAPS_INDEX_NVLINK,
            )
            caps_atomics = _normalize_nvml_int(
                getattr(nvml, "NVML_P2P_CAPS_INDEX_ATOMICS", NVML_P2P_CAPS_INDEX_ATOMICS),
                NVML_P2P_CAPS_INDEX_ATOMICS,
            )
            status_ok = _normalize_nvml_int(
                getattr(nvml, "NVML_P2P_STATUS_OK", NVML_P2P_STATUS_OK), NVML_P2P_STATUS_OK
            )
            has_topo = hasattr(nvml, "nvmlDeviceGetTopologyCommonAncestor")

            for i in range(len(handles)):
                for j in range(i + 1, len(handles)):
                    read_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_read
                    )
                    write_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_write
                    )
                    nvlink_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_nvlink
                    )
                    atomics_st = _safe_nvml_call(
                        nvml.nvmlDeviceGetP2PStatus, handles[i], handles[j], caps_atomics
                    )
                    read_ok = read_st == status_ok
                    write_ok = write_st == status_ok
                    nvlink_ok = nvlink_st == status_ok
                    atomics_ok = atomics_st == status_ok

                    topology_level: str | None = "nvlink" if nvlink_ok else None
                    if topology_level is None and has_topo:
                        raw_topo = _safe_nvml_call(
                            nvml.nvmlDeviceGetTopologyCommonAncestor, handles[i], handles[j]
                        )
                        if isinstance(raw_topo, int):
                            topology_level = _NVML_TOPOLOGY_LEVELS.get(raw_topo, str(raw_topo))
                        elif isinstance(raw_topo, str):
                            topology_level = raw_topo.lower()

                    if read_st is None and write_st is None:
                        link_status = "error"
                    elif read_ok and write_ok:
                        link_status = "ok"
                    else:
                        link_status = "unsupported"
                    if link_status == "ok":
                        p2p_pairs.append((i, j))
                    p2p_links.append(
                        P2PLink(
                            src_gpu_uuid=gpus[i].gpu_uuid,
                            dst_gpu_uuid=gpus[j].gpu_uuid,
                            src_pci_bus_id=gpus[i].pci_bus_id,
                            dst_pci_bus_id=gpus[j].pci_bus_id,
                            p2p_read_supported=read_ok,
                            p2p_write_supported=write_ok,
                            p2p_atomic_supported=atomics_ok,
                            nvlink_supported=nvlink_ok,
                            topology_level=topology_level,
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
    readiness = (
        readiness_reader(
            os_name=os_name,
            driver_version=driver_version,
            cuda_version=cuda_version,
            gpus=gpus,
            cpu=cpu,
        )
        if readiness_reader is not None
        else probe_runtime_readiness(
            os_name=os_name,
            driver_version=driver_version,
            cuda_version=cuda_version,
            gpus=gpus,
            cpu=cpu,
            p2p_ready=p2p_ready,
        )
    )

    return HardwareProfile(
        os_name=os_name,
        os_release=platform.release(),
        driver_version=driver_version,
        cuda_version=cuda_version,
        gpus=gpus,
        p2p_links=p2p_links,
        p2p_pairs=p2p_pairs,
        p2p_ready=p2p_ready,
        host_memory=host_memory,
        cpu=cpu,
        runtime_readiness=readiness,
    )
