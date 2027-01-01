"""Hardware discovery, rescan, and recent telemetry endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from chassis.daemon.security import require_admin
from chassis.hardware.drift import reconcile_hardware_drift
from chassis.hardware.probe import probe_hardware

router = APIRouter(
    prefix="/api/v1",
    tags=["hardware"],
    dependencies=[Depends(require_admin)],
)


@router.get("/hardware")
async def get_hardware(request: Request) -> dict:
    state = request.app.state.chassis
    return state.hardware.model_dump(mode="json")


@router.post("/hardware/rescan")
async def rescan_hardware(request: Request) -> dict:
    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    live_hw = await asyncio.to_thread(probe_hardware, settings, nvml_backend=state.nvml_backend)
    drift_report = reconcile_hardware_drift(state.config_store, live_hw)
    state.hardware = live_hw
    if drift_report.drifted:
        await state.audit_repo.record(
            category="drift",
            actor="user",
            action="hardware_rescan_drift",
            details={
                "driver_changed": drift_report.driver_changed,
                "gpus_added": drift_report.gpus_added,
                "gpus_removed": drift_report.gpus_removed,
                "pci_bus_shifts": drift_report.pci_bus_shifts,
                "affected_configs": drift_report.affected_configs,
            },
        )
    return {
        "hardware": live_hw.model_dump(mode="json"),
        "drifted": drift_report.drifted,
        "affected_configs": drift_report.affected_configs,
    }


@router.get("/telemetry/recent")
async def get_recent_telemetry(request: Request, limit: int = 60) -> dict:
    state = request.app.state.chassis
    bounded = max(1, min(int(limit), 3600))
    host_samples = await state.telemetry_repo.recent_host_samples(limit=bounded)
    gpu_samples = await state.telemetry_repo.recent_gpu_samples(limit=bounded * max(1, len(state.hardware.gpus)))
    return {
        "host": host_samples,
        "gpus": gpu_samples,
    }
