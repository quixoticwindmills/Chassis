"""API Roles routes (`config/roles.yaml`)."""

from __future__ import annotations

import contextlib
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from chassis.core.config_store import ConfigStore, ensure_role_tag_on_config
from chassis.core.models import ApiRole, RolesConfig
from chassis.daemon.security import require_scope_dep

router = APIRouter(prefix="/api/v1", tags=["roles"])


def _invalidate_configs_cache(state: Any) -> None:
    if hasattr(state.telemetry, "invalidate_configs_cache"):
        state.telemetry.invalidate_configs_cache()


async def _apply_router_best_effort(state: Any) -> None:
    with contextlib.suppress(Exception):
        await state.apply_router_config(force=False)


def _validate_roles_against_configs(roles: RolesConfig, store: ConfigStore) -> None:
    all_configs = store.list_configs()
    all_config_ids = {c.config_id for c in all_configs}
    enabled_config_ids = {
        config.config_id
        for config in all_configs
        if config.enabled and config.status != "disabled"
    }
    for role in roles.roles:
        if role.id in all_config_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Role id {role.id!r} collides with an existing config_id",
            )
        if role.config_id is not None and role.config_id not in enabled_config_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Role {role.id!r} targets unknown or disabled config {role.config_id!r}",
            )


@router.get("/roles", dependencies=[Depends(require_scope_dep("roles:read"))])
async def get_roles(request: Request) -> dict:
    state = request.app.state.chassis
    return state.config_store.load_roles().model_dump(mode="json")


@router.put("/roles", dependencies=[Depends(require_scope_dep("roles:write"))])
async def update_roles(roles: RolesConfig, request: Request) -> dict:
    state = request.app.state.chassis
    _validate_roles_against_configs(roles, state.config_store)
    state.config_store.save_roles(roles)
    tagged = False
    for role in roles.roles:
        if ensure_role_tag_on_config(state.config_store, role.id, role.config_id):
            tagged = True
    if tagged:
        _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="roles_updated",
        details={"roles": [role.id for role in roles.roles]},
    )
    return roles.model_dump(mode="json")


@router.post("/roles", status_code=201, dependencies=[Depends(require_scope_dep("roles:write"))])
async def create_role(role: ApiRole, request: Request) -> dict:
    state = request.app.state.chassis
    roles = state.config_store.load_roles()
    if roles.get(role.id) is not None:
        raise HTTPException(status_code=409, detail=f"Role {role.id!r} already exists")
    roles.upsert(role)
    _validate_roles_against_configs(roles, state.config_store)
    state.config_store.save_roles(roles)
    if ensure_role_tag_on_config(state.config_store, role.id, role.config_id):
        _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="role_created",
        target=role.id,
    )
    return role.model_dump(mode="json")


@router.put("/roles/{role_id}", dependencies=[Depends(require_scope_dep("roles:write"))])
async def update_role(role_id: str, role: ApiRole, request: Request) -> dict:
    if role.id != role_id:
        raise HTTPException(status_code=400, detail="Path role_id does not match payload role id")
    state = request.app.state.chassis
    roles = state.config_store.load_roles()
    roles.upsert(role)
    _validate_roles_against_configs(roles, state.config_store)
    state.config_store.save_roles(roles)
    if ensure_role_tag_on_config(state.config_store, role.id, role.config_id):
        _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="role_updated",
        target=role_id,
    )
    return role.model_dump(mode="json")


@router.delete("/roles/{role_id}", dependencies=[Depends(require_scope_dep("roles:write"))])
async def delete_role(role_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    roles = state.config_store.load_roles()
    if not roles.remove(role_id):
        raise HTTPException(status_code=404, detail=f"Role {role_id!r} not found")
    state.config_store.save_roles(roles)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="role_deleted",
        target=role_id,
    )
    return {"deleted": True, "role_id": role_id}
