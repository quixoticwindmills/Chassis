"""Exclusive evaluation lease routes (`POST/GET/DELETE /api/v1/leases`)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from chassis.daemon.security import require_scope, require_scope_dep
from chassis.ecosystem.leases import LeaseConflictError

router = APIRouter(prefix="/api/v1/leases", tags=["leases"])


class CreateLeaseRequest(BaseModel):
    mode: Literal["router_exclusive", "ephemeral_worker"] = "router_exclusive"
    target_config_id: str
    ttl_seconds: int = 300
    restrict_router_auth: bool = False
    power_limits_w: dict[str, int] | None = None


class RenewLeaseRequest(BaseModel):
    extend_seconds: int = 300


@router.get("", dependencies=[Depends(require_scope_dep("leases:read"))])
async def list_leases(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return {"leases": state.lease_manager.list_leases()}


@router.post("", status_code=201, dependencies=[Depends(require_scope_dep("leases:write"))])
async def acquire_lease(body: CreateLeaseRequest, request: Request) -> dict[str, Any]:
    if body.power_limits_w:
        require_scope(request, "power:write")
    state = request.app.state.chassis
    actor = str(request.scope.get("chassis_auth_actor", "user"))
    try:
        return await state.lease_manager.acquire(
            mode=body.mode,
            owner=actor,
            target_config_id=body.target_config_id,
            ttl_seconds=body.ttl_seconds,
            restrict_router_auth=body.restrict_router_auth,
            power_limits_w=body.power_limits_w,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LeaseConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _enforce_lease_ownership(state: Any, lease_id: str, request: Request) -> None:
    """Scoped plugin tokens may only mutate leases they own; local/admin callers may manage any."""
    if request.scope.get("chassis_auth_scopes") is None:
        return
    lease_state = state.lease_manager.get_lease(lease_id)
    if lease_state is None:
        return
    actor = str(request.scope.get("chassis_auth_actor", ""))
    if lease_state.record.owner != actor:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin {actor!r} cannot modify lease {lease_id!r} owned by {lease_state.record.owner!r}",
        )


@router.post(
    "/{lease_id}/renew",
    dependencies=[Depends(require_scope_dep("leases:write"))],
)
async def renew_lease(lease_id: str, body: RenewLeaseRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    _enforce_lease_ownership(state, lease_id, request)
    try:
        return await state.lease_manager.renew(lease_id, extend_seconds=body.extend_seconds)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete(
    "/{lease_id}",
    dependencies=[Depends(require_scope_dep("leases:write"))],
)
async def release_lease(lease_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    _enforce_lease_ownership(state, lease_id, request)
    released = await state.lease_manager.release(lease_id)
    if not released:
        raise HTTPException(status_code=404, detail=f"Lease {lease_id!r} not found")
    return {"released": True, "lease_id": lease_id}
