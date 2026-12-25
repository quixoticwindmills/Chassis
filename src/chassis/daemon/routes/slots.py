"""Slot CRUD endpoints (`config/slots.d/<slot_id>.yaml`)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from chassis.core.models import SlotConfig
from chassis.daemon.security import require_scope

router = APIRouter(prefix="/api/v1/slots", tags=["slots"])


@router.get("")
async def list_slots(request: Request) -> list[dict]:
    require_scope(request, "slots:read")
    state = request.app.state.chassis
    return [slot.model_dump(mode="json") for slot in state.config_store.list_slots()]


@router.get("/{slot_id}")
async def get_slot(slot_id: str, request: Request) -> dict:
    require_scope(request, "slots:read")
    state = request.app.state.chassis
    slot = state.config_store.load_slot(slot_id)
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    return slot.model_dump(mode="json")


@router.post("", status_code=201)
async def create_slot(slot: SlotConfig, request: Request) -> dict:
    require_scope(request, "slots:write")
    state = request.app.state.chassis
    if state.config_store.load_slot(slot.slot_id) is not None:
        raise HTTPException(status_code=409, detail=f"Slot {slot.slot_id!r} already exists")
    state.config_store.save_slot(slot)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_created",
        target=slot.slot_id,
    )
    return slot.model_dump(mode="json")


@router.put("/{slot_id}")
async def upsert_slot(slot_id: str, slot: SlotConfig, request: Request) -> dict:
    require_scope(request, "slots:write")
    if slot.slot_id != slot_id:
        raise HTTPException(status_code=400, detail="Path slot_id does not match payload slot_id")
    state = request.app.state.chassis
    if "virtual_aliases" not in slot.model_fields_set:
        existing = state.config_store.load_slot(slot_id)
        if existing is not None and existing.virtual_aliases:
            slot = slot.model_copy(update={"virtual_aliases": existing.virtual_aliases})
    state.config_store.save_slot(slot)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_updated",
        target=slot_id,
    )
    return slot.model_dump(mode="json")


@router.delete("/{slot_id}")
async def delete_slot(slot_id: str, request: Request) -> dict:
    require_scope(request, "slots:write")
    state = request.app.state.chassis
    deleted = state.config_store.delete_slot(slot_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_deleted",
        target=slot_id,
    )
    return {"deleted": True, "slot_id": slot_id}


@router.post("/{slot_id}/recalibrate", status_code=202)
async def recalibrate_slot(slot_id: str, request: Request) -> dict[str, Any]:
    """Queue a pause-isolated `quick` calibration run for a slot and clear stale drift flags."""
    require_scope(request, "slots:write")
    state = request.app.state.chassis
    slot = state.config_store.load_slot(slot_id)
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    artifact = state.artifact_registry.get_artifact(slot.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {slot.artifact_id!r} not found")

    slot.status = "uncalibrated"
    slot.drift_reasons = []
    state.config_store.save_slot(slot)

    lock = state.config_store.load_upstream_lock()
    comp_lock = lock.components.get(slot.engine_component)
    engine_ver = comp_lock.active_version if comp_lock and comp_lock.active_version else "local"

    run_id = await state.benchmark_runner.create_sweep_run(
        slot=slot,
        artifact=artifact,
        engine_version=engine_ver,
        mode="probe",
        profile_name="quick",
    )

    try:
        binary_path = state.workspace.resolve_component_binary(lock, slot.engine_component)
        adapter = state.registry.get(slot.engine_component)
        task = asyncio.create_task(
            state.benchmark_runner.execute_run(
                run_id=run_id,
                slot=slot,
                artifact=artifact,
                adapter=adapter,
                binary_path=binary_path,
                hw=state.hardware,
            ),
            name=f"chassis-recal-{run_id}",
        )
        state.background_tasks.add(task)
        task.add_done_callback(state.background_tasks.discard)
    except Exception:
        pass

    await state.audit_repo.record(
        category="drift",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_recalibration_started",
        target=slot_id,
        details={"run_id": run_id},
    )
    return {"slot_id": slot_id, "run_id": run_id, "status": "queued"}
