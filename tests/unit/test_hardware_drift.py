"""Unit tests for hardware probing (1..N GPUs, display vs headless, P2P) and drift detection."""

from __future__ import annotations

from pathlib import Path

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    HostMemoryInfo,
    SettingsConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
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
    assert len(hw_ok.p2p_links) == 1
    assert hw_ok.p2p_links[0].status == "ok"

    hw_no_p2p = probe_hardware(
        settings,
        nvml_backend=make_heterogeneous_dual_nvml(p2p_ok=False),
        host_memory_reader=_fixed_host_mem,
    )
    assert hw_no_p2p.p2p_ready is False
    assert hw_no_p2p.p2p_links[0].status == "unsupported"


def test_drift_pci_shift_and_driver_upgrade_flags_slots(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    nvml_boot1 = make_heterogeneous_dual_nvml(p2p_ok=True)
    hw1 = probe_hardware(nvml_backend=nvml_boot1, host_memory_reader=_fixed_host_mem)
    store.save_hardware(hw1)

    slot_gpu1 = SlotConfig(
        slot_id="qwen4-35b-gpu1",
        status="ready",
        artifact_id="sha256:abc",
        engine_component="strata:basalt",
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu1",
                    pci_bus_id=hw1.gpus[1].pci_bus_id,
                    gpu_uuid=hw1.gpus[1].gpu_uuid,
                )
            ],
            observed_peak_mib={"gpu1": 24000},
            calibrated_capacities_mib={"gpu1": 26880},
        ),
    )
    slot_disabled = SlotConfig(
        slot_id="disabled-slot",
        enabled=False,
        status="disabled",
        artifact_id="sha256:def",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu0",
                    pci_bus_id=hw1.gpus[0].pci_bus_id,
                    gpu_uuid=hw1.gpus[0].gpu_uuid,
                )
            ]
        ),
    )
    store.save_slot(slot_gpu1)
    store.save_slot(slot_disabled)

    # Simulate boot 2: driver upgraded AND GPU1 moved PCI bus ID from 0000:0a:00.0 -> 0000:0c:00.0
    nvml_boot2 = make_heterogeneous_dual_nvml(p2p_ok=True)
    nvml_boot2.driver_version = "580.10.01"
    nvml_boot2.gpus[1].pci_bus_id = "00000000:0C:00.0"
    hw2 = probe_hardware(nvml_backend=nvml_boot2, host_memory_reader=_fixed_host_mem)

    report = reconcile_hardware_drift(store, hw2)
    assert report.drifted is True
    assert report.driver_changed == ("575.51.02", "580.10.01")
    assert hw2.gpus[1].gpu_uuid in report.pci_bus_shifts
    assert "qwen4-35b-gpu1" in report.affected_slots
    assert "disabled-slot" not in report.affected_slots

    reloaded = store.load_slot("qwen4-35b-gpu1")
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

    slot_gpu1 = SlotConfig(
        slot_id="slot-5090",
        status="ready",
        artifact_id="sha256:111",
        engine_component="strata:basalt",
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu1",
                    pci_bus_id=hw1.gpus[1].pci_bus_id,
                    gpu_uuid=hw1.gpus[1].gpu_uuid,
                )
            ],
            calibrated_capacities_mib={"gpu1": 30000},
        ),
    )
    store.save_slot(slot_gpu1)

    # Remove GPU1 on next boot
    nvml2 = FakeNVML(
        gpus=[FakeGpuState(**nvml1.gpus[0].__dict__)],
        driver_version=nvml1.driver_version,
        cuda_driver_version=nvml1.cuda_driver_version,
    )
    hw2 = probe_hardware(nvml_backend=nvml2, host_memory_reader=_fixed_host_mem)
    report = reconcile_hardware_drift(store, hw2)

    assert hw1.gpus[1].gpu_uuid in report.gpus_removed
    reloaded = store.load_slot("slot-5090")
    assert reloaded is not None
    assert reloaded.status == "needs_recalibration"
    assert any("gpu_missing" in r for r in reloaded.drift_reasons)
