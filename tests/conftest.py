"""Shared pytest fixtures and helpers for Chassis unit and integration tests."""

from __future__ import annotations

import socket

import pytest

from chassis.core.models import GpuInfo, HardwareProfile, HostMemoryInfo


@pytest.fixture
def free_port() -> int:
    """Return an ephemeral free loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def single_3090_hw() -> HardwareProfile:
    """Canonical single RTX 3090 HardwareProfile for offline tests."""
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        cuda_version="13.0",
        p2p_ready=False,
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                pcie_gen=4,
                pcie_width=16,
                power_min_w=100.0,
                power_max_w=350.0,
                power_default_w=350.0,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )
