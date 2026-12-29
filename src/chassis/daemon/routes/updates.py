"""Update assessment, atomic promotion, and rollback routes (`/api/v1/updates/*`)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from chassis.daemon.routes.engines import run_component_doctor
from chassis.daemon.security import require_admin

router = APIRouter(
    prefix="/api/v1/updates",
    tags=["updates"],
    dependencies=[Depends(require_admin)],
)


def _repo_meta(repo: str | None) -> dict[str, str]:
    if not repo:
        return {}
    return {
        "repo": repo,
        "github_url": f"https://github.com/{repo}",
        "releases_url": f"https://github.com/{repo}/releases",
    }


class UpdateAssessRequest(BaseModel):
    candidate_version: str
    source: str
    binary_relpath: str
    expected_sha256: str | None = None
    platform: str = "linux-amd64"
    canary_config_id: str | None = None


class UpdatePromoteRequest(BaseModel):
    version: str
    restart_router_if_needed: bool = True
    force: bool = False


@router.get("")
async def list_updates(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    lock = state.config_store.load_upstream_lock()
    return {
        "upstream_lock": lock.model_dump(mode="json"),
        "staged_candidates": state.update_manager.list_staged_candidates(),
        "router_meta": _repo_meta(state.registry.get_repo("llama-swap")),
        "adapters": [
            {
                "component": f"{a.family}:{a.variant}",
                "family": a.family,
                "variant": a.variant,
                "supported_formats": list(getattr(a, "supported_formats", ())),
                "protocols": list(a.protocols),
                "lora_capability": a.lora_capability,
                "matches_hardware": a.matches_hardware(state.hardware),
                **_repo_meta(state.registry.get_repo(f"{a.family}:{a.variant}")),
            }
            for a in state.registry.list_all()
        ],
    }


@router.post("/{component}/doctor")
async def run_engine_doctor(component: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return await run_component_doctor(state, component)


@router.post("/{component}/assess")
async def assess_component_update(
    component: str,
    body: UpdateAssessRequest,
    request: Request,
) -> dict[str, Any]:
    state = request.app.state.chassis
    canary_config = state.config_store.load_config(body.canary_config_id) if body.canary_config_id else None
    canary_art = (
        state.artifact_registry.get_artifact(canary_config.artifact_id)
        if canary_config is not None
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
            canary_config=canary_config,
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
            force=body.force,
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
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
