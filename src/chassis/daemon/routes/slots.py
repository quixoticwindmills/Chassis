"""Slot CRUD endpoints (`config/slots.d/<slot_id>.yaml`)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from chassis.core.models import SlotConfig
from chassis.daemon.security import require_scope_dep

router = APIRouter(prefix="/api/v1/slots", tags=["slots"])


@router.get("", dependencies=[Depends(require_scope_dep("slots:read"))])
async def list_slots(request: Request) -> list[dict]:
    state = request.app.state.chassis
    return [slot.model_dump(mode="json") for slot in state.config_store.list_slots()]


@router.get("/{slot_id}", dependencies=[Depends(require_scope_dep("slots:read"))])
async def get_slot(slot_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    try:
        slot = state.config_store.load_slot(slot_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    return slot.model_dump(mode="json")


@router.post("", status_code=201, dependencies=[Depends(require_scope_dep("slots:write"))])
async def create_slot(slot: SlotConfig, request: Request) -> dict:
    state = request.app.state.chassis
    if state.config_store.load_slot(slot.slot_id) is not None:
        raise HTTPException(status_code=409, detail=f"Slot {slot.slot_id!r} already exists")
    state.config_store.save_slot(slot)
    if hasattr(state.telemetry, "invalidate_slots_cache"):
        state.telemetry.invalidate_slots_cache()
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_created",
        target=slot.slot_id,
    )
    return slot.model_dump(mode="json")


@router.put("/{slot_id}", dependencies=[Depends(require_scope_dep("slots:write"))])
async def upsert_slot(slot_id: str, slot: SlotConfig, request: Request) -> dict:
    if slot.slot_id != slot_id:
        raise HTTPException(status_code=400, detail="Path slot_id does not match payload slot_id")
    state = request.app.state.chassis
    if "virtual_aliases" not in slot.model_fields_set:
        existing = state.config_store.load_slot(slot_id)
        if existing is not None and existing.virtual_aliases:
            slot = slot.model_copy(update={"virtual_aliases": existing.virtual_aliases})
    state.config_store.save_slot(slot)
    if hasattr(state.telemetry, "invalidate_slots_cache"):
        state.telemetry.invalidate_slots_cache()
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_updated",
        target=slot_id,
    )
    return slot.model_dump(mode="json")


@router.delete("/{slot_id}", dependencies=[Depends(require_scope_dep("slots:write"))])
async def delete_slot(slot_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    try:
        deleted = state.config_store.delete_slot(slot_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    if hasattr(state.telemetry, "invalidate_slots_cache"):
        state.telemetry.invalidate_slots_cache()
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_deleted",
        target=slot_id,
    )
    return {"deleted": True, "slot_id": slot_id}


@router.post(
    "/{slot_id}/recalibrate",
    status_code=202,
    dependencies=[Depends(require_scope_dep("slots:write"))],
)
async def recalibrate_slot(slot_id: str, request: Request) -> dict[str, Any]:
    """Queue a pause-isolated `quick` calibration run for a slot and clear stale drift flags."""
    state = request.app.state.chassis
    try:
        slot = state.config_store.load_slot(slot_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id!r} not found")
    artifact = state.artifact_registry.get_artifact(slot.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {slot.artifact_id!r} not found")

    lock = state.config_store.load_upstream_lock()
    try:
        state.workspace.resolve_component_binary(lock, slot.engine_component)
        state.registry.get(slot.engine_component)
    except Exception as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Engine binary for {slot.engine_component!r} is not installed or invalid: {exc}",
        ) from exc

    slot.status = "uncalibrated"
    slot.drift_reasons = []
    state.config_store.save_slot(slot)
    if hasattr(state.telemetry, "invalidate_slots_cache"):
        state.telemetry.invalidate_slots_cache()

    from chassis.daemon.routes.bench import schedule_benchmark_run

    run_id = await schedule_benchmark_run(
        state,
        slot=slot,
        artifact=artifact,
        mode="probe",
        profile_name="quick",
        task_prefix="chassis-recal",
        require_binary=True,
    )

    await state.audit_repo.record(
        category="drift",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="slot_recalibration_started",
        target=slot_id,
        details={"run_id": run_id},
    )
    return {"slot_id": slot_id, "run_id": run_id, "status": "queued"}
