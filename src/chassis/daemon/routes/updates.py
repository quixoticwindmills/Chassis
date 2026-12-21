"""Update assessment, atomic promotion, and rollback routes (`/api/v1/updates/*`)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/updates", tags=["updates"])


class UpdateAssessRequest(BaseModel):
    candidate_version: str
    source: str
    binary_relpath: str
    expected_sha256: str | None = None
    platform: str = "linux-amd64"
    canary_slot_id: str | None = None


class UpdatePromoteRequest(BaseModel):
    version: str
    restart_router_if_needed: bool = True


@router.get("")
async def list_updates(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    lock = state.config_store.load_upstream_lock()
    return {
        "upstream_lock": lock.model_dump(mode="json"),
        "adapters": [
            {
                "component": f"{a.family}:{a.variant}",
                "family": a.family,
                "variant": a.variant,
                "protocols": list(a.protocols),
                "lora_capability": a.lora_capability,
                "matches_hardware": a.matches_hardware(state.hardware),
            }
            for a in state.registry.list_all()
        ],
    }


@router.post("/{component}/assess")
async def assess_component_update(
    component: str,
    body: UpdateAssessRequest,
    request: Request,
) -> dict[str, Any]:
    state = request.app.state.chassis
    canary_slot = state.config_store.load_slot(body.canary_slot_id) if body.canary_slot_id else None
    canary_art = (
        state.artifact_registry.get_artifact(canary_slot.artifact_id)
        if canary_slot is not None
        else None
    )
    try:
        report = await state.update_manager.assess(
            component=component,
            candidate_version=body.candidate_version,
            source=body.source,
            binary_relpath=body.binary_relpath,
            hw=state.hardware,
            expected_sha256=body.expected_sha256,
            platform_label=body.platform,
            canary_slot=canary_slot,
            canary_artifact=canary_art,
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return asdict(report)


@router.post("/{component}/promote")
async def promote_component_update(
    component: str,
    body: UpdatePromoteRequest,
    request: Request,
) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        return await state.update_manager.promote(
            component=component,
            version=body.version,
            hw=state.hardware,
            config_validator=state._config_validator_override,
            restart_router_if_needed=body.restart_router_if_needed,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{component}/rollback")
async def rollback_component_update(component: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        return await state.update_manager.rollback(
            component=component,
            hw=state.hardware,
            config_validator=state._config_validator_override,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
