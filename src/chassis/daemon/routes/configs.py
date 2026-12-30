"""Config CRUD endpoints (`config/configs.d/<config_id>.yaml`)."""

from __future__ import annotations

import contextlib
from typing import Any

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from chassis.core.models import RunConfig
from chassis.daemon.security import require_scope_dep

router = APIRouter(prefix="/api/v1/configs", tags=["configs"])


def _invalidate_configs_cache(state: Any) -> None:
    if hasattr(state.telemetry, "invalidate_configs_cache"):
        state.telemetry.invalidate_configs_cache()


async def _apply_router_best_effort(state: Any) -> None:
    with contextlib.suppress(Exception):
        await state.apply_router_config(force=False)


def _role_ids(state: Any) -> set[str]:
    return {role.id for role in state.config_store.load_roles().roles}


def _check_role_collision(state: Any, config_id: str) -> None:
    if config_id in _role_ids(state):
        raise HTTPException(
            status_code=400,
            detail=f"Config id {config_id!r} collides with an existing API role id",
        )


@router.get("", dependencies=[Depends(require_scope_dep("configs:read"))])
async def list_configs(request: Request) -> list[dict]:
    state = request.app.state.chassis
    return [config.model_dump(mode="json") for config in state.config_store.list_configs()]


@router.get("/{config_id}", dependencies=[Depends(require_scope_dep("configs:read"))])
async def get_config(config_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    try:
        config = state.config_store.load_config(config_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if config is None:
        raise HTTPException(status_code=404, detail=f"Config {config_id!r} not found")
    return config.model_dump(mode="json")


@router.get("/{config_id}/export", dependencies=[Depends(require_scope_dep("configs:read"))])
async def export_config(config_id: str, request: Request) -> Response:
    state = request.app.state.chassis
    try:
        config = state.config_store.load_config(config_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if config is None:
        raise HTTPException(status_code=404, detail=f"Config {config_id!r} not found")
    return Response(
        content=yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        media_type="application/x-yaml",
        headers={"Content-Disposition": f'attachment; filename="{config.config_id}.yaml"'},
    )


@router.post("", status_code=201, dependencies=[Depends(require_scope_dep("configs:write"))])
async def create_config(config: RunConfig, request: Request) -> dict:
    state = request.app.state.chassis
    if state.config_store.load_config(config.config_id) is not None:
        raise HTTPException(status_code=409, detail=f"Config {config.config_id!r} already exists")
    _check_role_collision(state, config.config_id)
    if not config.tags and config.artifact_id:
        from chassis.daemon.routes.system import resolve_families_with_artifacts

        families_cfg = state.config_store.load_model_families()
        resolved_families = resolve_families_with_artifacts(
            families_cfg, state.artifact_registry.list_artifacts()
        )
        matched_family = next(
            (f for f in resolved_families if config.artifact_id in f.get("artifact_ids", [])),
            None,
        )
        if matched_family is None:
            matched_saved = next(
                (f for f in families_cfg.families if config.artifact_id in f.artifact_ids),
                None,
            )
            default_tags = list(matched_saved.default_tags) if matched_saved else []
        else:
            default_tags = list(matched_family.get("default_tags") or [])
        if default_tags:
            config = config.model_copy(update={"tags": default_tags})
    state.config_store.save_config(config)
    _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="config_created",
        target=config.config_id,
    )
    return config.model_dump(mode="json")


@router.put("/{config_id}", dependencies=[Depends(require_scope_dep("configs:write"))])
async def upsert_config(config_id: str, config: RunConfig, request: Request) -> dict:
    if config.config_id != config_id:
        raise HTTPException(status_code=400, detail="Path config_id does not match payload config_id")
    state = request.app.state.chassis
    _check_role_collision(state, config_id)
    if not config.enabled or config.status == "disabled":
        roles = state.config_store.load_roles()
        if roles.unpin_config(config_id):
            state.config_store.save_roles(roles)
    state.config_store.save_config(config)
    _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="config_updated",
        target=config_id,
    )
    return config.model_dump(mode="json")


@router.delete("/{config_id}", dependencies=[Depends(require_scope_dep("configs:write"))])
async def delete_config(config_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    try:
        deleted = state.config_store.delete_config(config_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Config {config_id!r} not found")
    roles = state.config_store.load_roles()
    unpinned = roles.unpin_config(config_id)
    if unpinned:
        state.config_store.save_roles(roles)
    _invalidate_configs_cache(state)
    await _apply_router_best_effort(state)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="config_deleted",
        target=config_id,
    )
    return {"deleted": True, "config_id": config_id, "unpinned_roles": unpinned}


@router.post(
    "/{config_id}/recalibrate",
    status_code=202,
    dependencies=[Depends(require_scope_dep("configs:write"))],
)
async def recalibrate_config(config_id: str, request: Request) -> dict[str, Any]:
    """Queue a pause-isolated `quick` calibration run for a config and clear stale drift flags."""
    state = request.app.state.chassis
    try:
        config = state.config_store.load_config(config_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if config is None:
        raise HTTPException(status_code=404, detail=f"Config {config_id!r} not found")
    artifact = state.artifact_registry.get_artifact(config.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {config.artifact_id!r} not found")

    lock = state.config_store.load_upstream_lock()
    try:
        state.workspace.resolve_component_binary(lock, config.engine_component)
        state.registry.get(config.engine_component)
    except Exception as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Engine binary for {config.engine_component!r} is not installed or invalid: {exc}",
        ) from exc

    config.status = "uncalibrated"
    config.drift_reasons = []
    state.config_store.save_config(config)
    _invalidate_configs_cache(state)

    from chassis.daemon.routes.bench import schedule_benchmark_run

    run_id = await schedule_benchmark_run(
        state,
        config=config,
        artifact=artifact,
        mode="probe",
        profile_name="quick",
        task_prefix="chassis-recal",
        require_binary=True,
    )

    await state.audit_repo.record(
        category="drift",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="config_recalibration_started",
        target=config_id,
        details={"run_id": run_id},
    )
    return {"config_id": config_id, "run_id": run_id, "status": "queued"}
