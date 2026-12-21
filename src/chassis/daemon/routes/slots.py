"""Slot CRUD endpoints (`config/slots.d/<slot_id>.yaml`)."""

from __future__ import annotations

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
