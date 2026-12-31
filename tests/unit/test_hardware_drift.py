"""Unit tests for hardware probing (1..N GPUs, display vs headless, P2P) and drift detection."""

from __future__ import annotations

from pathlib import Path

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    HostMemoryInfo,
    RunConfig,
    SettingsConfig,
)
from chassis.core.workspace import Workspace
from chassis.hardware.drift import reconcile_hardware_drift
from chassis.hardware.probe import probe_hardware
from tests.fakes.fake_nvml import (
    FakeGpuState,
    FakeNVML,
    make_heterogeneous_dual_nvml,
    make_single_3090_nvml,
)


def _fixed_host_mem() -> HostMemoryInfo:
    return HostMemoryInfo(
        ram_total_mib=65536,
        ram_usable_mib=61440,
        ram_available_mib=52000,
        swap_total_mib=8192,
        zram_total_mib=4096,
    )


class _TupleCapsFakeNVML(FakeNVML):
    NVML_P2P_CAPS_INDEX_READ = (0,)
    NVML_P2P_CAPS_INDEX_WRITE = (1,)
    NVML_P2P_CAPS_INDEX_NVLINK = (2,)
    NVML_P2P_CAPS_INDEX_ATOMICS = (3,)
    NVML_P2P_STATUS_OK = (0,)

    def nvmlDeviceGetP2PStatus(self, handle1: int, handle2: int, caps_index: int) -> int:
        if isinstance(caps_index, bool) or not isinstance(caps_index, int):
            raise TypeError(f"caps_index must be int, got {type(caps_index).__name__}")
        if caps_index == 2:
            return 0 if self.nvlink_ok else 5
        if caps_index in (0, 1, 3):
            return 0 if self.p2p_ok else 5
        return 5


def test_probe_single_gpu_display_vs_headless() -> None:
    settings = SettingsConfig(display_gpu_headroom_mib=1024, headless_gpu_headroom_mib=256)

    display_profile = probe_hardware(
        settings,
        nvml_backend=make_single_3090_nvml(display_attached=True),
        host_memory_reader=_fixed_host_mem,
    )
    assert len(display_profile.gpus) == 1
    g0 = display_profile.gpus[0]
    assert g0.pool == "gpu0"
    assert g0.pci_bus_id == "0000:01:00.0"
    assert g0.sm_arch == "sm_86"
    assert g0.display_attached is True
    assert g0.reserved_headroom_mib == 1024
    assert g0.vram_usable_mib == 24576 - 1024
    assert display_profile.cuda_version == "12.8"
    assert display_profile.p2p_ready is False

    headless_profile = probe_hardware(
        settings,
        nvml_backend=make_single_3090_nvml(display_attached=False),
        host_memory_reader=_fixed_host_mem,
    )
    assert headless_profile.gpus[0].display_attached is False
    assert headless_profile.gpus[0].vram_usable_mib == 24576 - 256


def test_probe_heterogeneous_dual_gpu_and_p2p() -> None:
    settings = SettingsConfig(display_gpu_headroom_mib=1024, headless_gpu_headroom_mib=256)

    hw_ok = probe_hardware(
        settings,
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=True),
        host_memory_reader=_fixed_host_mem,
    )
    assert len(hw_ok.gpus) == 2
    assert hw_ok.gpus[0].sm_arch == "sm_86"
    assert hw_ok.gpus[0].display_attached is True
    assert hw_ok.gpus[1].sm_arch == "sm_120"
    assert hw_ok.gpus[1].display_attached is False
    assert hw_ok.gpus[1].pci_bus_id == "0000:0a:00.0"
    assert hw_ok.p2p_ready is True
    assert hw_ok.p2p_pairs == [(0, 1)]
    assert len(hw_ok.p2p_links) == 1
    assert hw_ok.p2p_links[0].status == "ok"

    hw_no_p2p = probe_hardware(
        settings,
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=False),
        host_memory_reader=_fixed_host_mem,
    )
    assert hw_no_p2p.p2p_ready is False
    assert hw_no_p2p.p2p_pairs == []
    assert hw_no_p2p.p2p_links[0].status == "unsupported"


def test_probe_p2p_tuple_caps_constants_are_normalized() -> None:
    nvml = _TupleCapsFakeNVML(
        gpus=[
            FakeGpuState(
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-aaaa1111-2222-3333-4444-555555555555",
                pci_bus_id="00000000:01:00.0",
                sm_major=8,
                sm_minor=6,
                vram_total_mib=24576,
                display_active=1,
            ),
            FakeGpuState(
                name="NVIDIA GeForce RTX 5090",
                uuid="GPU-bbbb1111-2222-3333-4444-555555555555",
                pci_bus_id="00000000:0A:00.0",
                sm_major=12,
                sm_minor=0,
                vram_total_mib=32768,
                display_active=0,
            ),
        ],
        driver_version="575.51.02",
        cuda_driver_version=13000,
        p2p_ok=True,
        nvlink_ok=False,
    )

    hw = probe_hardware(nvml_backend=nvml, host_memory_reader=_fixed_host_mem)

    assert len(hw.p2p_links) == 1
    assert hw.p2p_links[0].p2p_read_supported is True
    assert hw.p2p_links[0].p2p_write_supported is True
    assert hw.p2p_links[0].p2p_atomic_supported is True
    assert hw.p2p_links[0].nvlink_supported is False
    assert hw.p2p_links[0].status == "ok"
    assert hw.p2p_pairs == [(0, 1)]
    assert hw.p2p_ready is True


def test_drift_pci_shift_and_driver_upgrade_flags_slots(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    nvml_boot1 = make_heterogeneous_dual_nvml(p2p_ok=True)
    hw1 = probe_hardware(nvml_backend=nvml_boot1, host_memory_reader=_fixed_host_mem)
    store.save_hardware(hw1)

    slot_gpu1 = RunConfig(
        config_id="qwen4-35b-gpu1",
        status="ready",
        artifact_id="sha256:abc",
        engine_component="strata:basalt",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu1",
                    pci_bus_id=hw1.gpus[1].pci_bus_id,
                    gpu_uuid=hw1.gpus[1].gpu_uuid,
                )
            ],
            observed_peak_mib={"gpu1": 24000},
            calibrated_capacities_mib={"gpu1": 26880},
        ),
    )
    slot_disabled = RunConfig(
        config_id="disabled-slot",
        enabled=False,
        status="disabled",
        artifact_id="sha256:def",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=hw1.gpus[0].pci_bus_id,
                    gpu_uuid=hw1.gpus[0].gpu_uuid,
                )
            ]
        ),
    )
    store.save_config(slot_gpu1)
    store.save_config(slot_disabled)

    # Simulate boot 2: driver upgraded AND GPU1 moved PCI bus ID from 0000:0a:00.0 -> 0000:0c:00.0
    nvml_boot2 = make_heterogeneous_dual_nvml(p2p_ok=True)
    nvml_boot2.driver_version = "580.10.01"
    nvml_boot2.gpus[1].pci_bus_id = "00000000:0C:00.0"
    hw2 = probe_hardware(nvml_backend=nvml_boot2, host_memory_reader=_fixed_host_mem)

    report = reconcile_hardware_drift(store, hw2)
    assert report.drifted is True
    assert report.driver_changed == ("575.51.02", "580.10.01")
    assert hw2.gpus[1].gpu_uuid in report.pci_bus_shifts
    assert "qwen4-35b-gpu1" in report.affected_configs
    assert "disabled-slot" not in report.affected_configs

    reloaded = store.load_config("qwen4-35b-gpu1")
    assert reloaded is not None
    assert reloaded.status == "needs_recalibration"
    assert reloaded.placement.gpus[0].pci_bus_id == "0000:0c:00.0"
    assert any("driver_version_changed" in r for r in reloaded.drift_reasons)
    assert any("pci_bus_shifted" in r for r in reloaded.drift_reasons)


def test_drift_gpu_removed_and_vram_headroom_shrink(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    nvml1 = make_heterogeneous_dual_nvml(p2p_ok=True)
    hw1 = probe_hardware(nvml_backend=nvml1, host_memory_reader=_fixed_host_mem)
    store.save_hardware(hw1)

    slot_gpu1 = RunConfig(
        config_id="slot-5090",
        status="ready",
        artifact_id="sha256:111",
        engine_component="strata:basalt",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu1",
                    pci_bus_id=hw1.gpus[1].pci_bus_id,
                    gpu_uuid=hw1.gpus[1].gpu_uuid,
                )
            ],
            calibrated_capacities_mib={"gpu1": 30000},
        ),
    )
    store.save_config(slot_gpu1)

    # Remove GPU1 on next boot
    nvml2 = FakeNVML(
        gpus=[FakeGpuState(**nvml1.gpus[0].__dict__)],
        driver_version=nvml1.driver_version,
        cuda_driver_version=nvml1.cuda_driver_version,
    )
    hw2 = probe_hardware(nvml_backend=nvml2, host_memory_reader=_fixed_host_mem)
    report = reconcile_hardware_drift(store, hw2)

    assert hw1.gpus[1].gpu_uuid in report.gpus_removed
    reloaded = store.load_config("slot-5090")
    assert reloaded is not None
    assert reloaded.status == "needs_recalibration"
    assert any("gpu_missing" in r for r in reloaded.drift_reasons)


def test_probe_pcie_max_vs_idle_curr_rebar_nvlink_cpu_and_readiness(tmp_path: Path) -> None:
    from chassis.core.models import CpuInfo, RuntimeReadiness
    from chassis.hardware.probe import build_readiness_warnings, probe_cpu

    # 1. Idle GPU drops CurrPcieLinkGeneration to Gen1, while MaxPcieLinkGeneration is Gen4 x16
    nvml = FakeNVML(
        gpus=[
            FakeGpuState(
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-3090-A",
                pci_bus_id="0000:01:00.0",
                vram_total_mib=24576,
                bar1_total_mib=256,  # ReBAR OFF!
                pcie_gen=4,
                pcie_width=16,
                pcie_curr_gen=1,
                pcie_curr_width=16,
                persistence_mode=0,
            ),
            FakeGpuState(
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-3090-B",
                pci_bus_id="0000:09:00.0",
                vram_total_mib=24576,
                bar1_total_mib=32768,  # ReBAR ON!
                pcie_gen=4,
                pcie_width=4,  # x4 slot warning
                pcie_curr_gen=1,
                pcie_curr_width=4,
                persistence_mode=1,
            ),
        ],
        driver_version="580.65.06",
        cuda_driver_version=13000,
        p2p_ok=True,
        nvlink_ok=True,
    )

    hw = probe_hardware(
        nvml_backend=nvml,
        host_memory_reader=_fixed_host_mem,
        cpu_reader=lambda: CpuInfo(
            model_name="AMD Ryzen 9 7950X",
            arch="x86_64",
            physical_cores=16,
            logical_cores=32,
            recommended_threads=15,
            simd_flags=["avx2", "fma", "f16c", "avx512f", "avx512_vnni"],
            numa_nodes=1,
        ),
    )

    assert hw.gpus[0].pcie_gen == 4
    assert hw.gpus[0].pcie_curr_gen == 1
    assert hw.gpus[0].rebar_enabled is False
    assert hw.gpus[0].persistence_mode is False
    assert hw.gpus[1].rebar_enabled is True
    assert hw.gpus[1].pcie_width == 4
    assert hw.p2p_links[0].nvlink_supported is True
    assert hw.p2p_links[0].topology_level == "nvlink"
    assert hw.cpu is not None and "avx512f" in hw.cpu.simd_flags

    # 2. Verify synthetic /proc/cpuinfo + NUMA parsing
    fake_cpuinfo = tmp_path / "cpuinfo"
    fake_cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: Test EPYC\nflags\t\t: fpu avx2 fma f16c avx512f avx512_vnni\n",
        encoding="utf-8",
    )
    fake_numa = tmp_path / "online"
    fake_numa.write_text("0-1\n", encoding="utf-8")
    parsed_cpu = probe_cpu(cpuinfo_path=fake_cpuinfo, numa_online_path=fake_numa)
    assert parsed_cpu.model_name == "Test EPYC"
    assert "avx2" in parsed_cpu.simd_flags and "avx512_vnni" in parsed_cpu.simd_flags

    # 3. Verify actionable readiness warnings
    readiness = RuntimeReadiness(
        glibc_version="2.35",
        cublas_13_available=False,
        memlock_unlimited=False,
        memlock_limit_mib=8,
    )
    warns = build_readiness_warnings(
        os_name="Linux",
        driver_version="580.65.06",
        cuda_version="13.0",
        gpus=hw.gpus,
        cpu=hw.cpu,
        readiness=readiness,
    )
    joined = "\n".join(warns)
    assert "Resizable BAR" in joined
    assert "PCIe link width is x4" in joined
    assert "Persistence Mode is OFF" in joined
    assert "RLIMIT_MEMLOCK" in joined
    assert "glibc 2.35" in joined
    assert "libcublas.so.13" in joined


def test_probe_cpu_ignores_arch_only_processor_string(tmp_path: Path, monkeypatch) -> None:
    from chassis.hardware.probe import probe_cpu

    fake_cpuinfo = tmp_path / "cpuinfo"
    fake_cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X\nflags\t\t: avx2 fma\n",
        encoding="utf-8",
    )
    fake_numa = tmp_path / "online"
    fake_numa.write_text("0\n", encoding="utf-8")

    monkeypatch.setattr("chassis.hardware.probe.platform.processor", lambda: "x86_64")
    cpu_x86 = probe_cpu(cpuinfo_path=fake_cpuinfo, numa_online_path=fake_numa)
    assert cpu_x86.model_name == "AMD Ryzen 9 9950X"

    monkeypatch.setattr("chassis.hardware.probe.platform.processor", lambda: "aarch64")
    cpu_arm = probe_cpu(cpuinfo_path=fake_cpuinfo, numa_online_path=fake_numa)
    assert cpu_arm.model_name == "AMD Ryzen 9 9950X"


def test_drift_gpu_pool_swap_rekeys_capacities_and_observed_peaks(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    nvml_boot1 = make_heterogeneous_dual_nvml(p2p_ok=True)
    hw1 = probe_hardware(nvml_backend=nvml_boot1, host_memory_reader=_fixed_host_mem)
    store.save_hardware(hw1)

    slot_dual = RunConfig(
        config_id="dual-swap-slot",
        status="ready",
        artifact_id="sha256:swap",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=hw1.gpus[0].pci_bus_id,
                    gpu_uuid=hw1.gpus[0].gpu_uuid,
                ),
                ConfigGpuBinding(
                    pool="gpu1",
                    pci_bus_id=hw1.gpus[1].pci_bus_id,
                    gpu_uuid=hw1.gpus[1].gpu_uuid,
                ),
            ],
            observed_peak_mib={"gpu0": 20000, "gpu1": 28000},
            calibrated_capacities_mib={"gpu0": 22000, "gpu1": 30000},
        ),
    )
    store.save_config(slot_dual)

    # Swap GPU enumeration order on boot 2 (gpu0 <-> gpu1)
    nvml_boot2 = FakeNVML(
        gpus=[
            FakeGpuState(**nvml_boot1.gpus[1].__dict__),
            FakeGpuState(**nvml_boot1.gpus[0].__dict__),
        ],
        driver_version=nvml_boot1.driver_version,
        cuda_driver_version=nvml_boot1.cuda_driver_version,
        p2p_ok=True,
    )
    hw2 = probe_hardware(nvml_backend=nvml_boot2, host_memory_reader=_fixed_host_mem)
    report = reconcile_hardware_drift(store, hw2)

    assert report.drifted is True
    assert "dual-swap-slot" in report.affected_configs

    reloaded = store.load_config("dual-swap-slot")
    assert reloaded is not None
    assert reloaded.status == "needs_recalibration"
    assert reloaded.placement.gpus[0].pool == "gpu1"
    assert reloaded.placement.gpus[1].pool == "gpu0"
    assert reloaded.placement.calibrated_capacities_mib == {"gpu1": 22000, "gpu0": 30000}
    assert reloaded.placement.observed_peak_mib == {"gpu1": 20000, "gpu0": 28000}
    assert any("gpu_pool_reindexed" in r for r in reloaded.drift_reasons)
