"""Update assessment, atomic promotion, and rollback routes (`/api/v1/updates/*`)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/updates", tags=["updates"])

_UPSTREAM_REPOS: dict[str, dict[str, str]] = {
    "llama-swap": {
        "repo": "mostlygeek/llama-swap",
        "github_url": "https://github.com/mostlygeek/llama-swap",
        "releases_url": "https://github.com/mostlygeek/llama-swap/releases",
    },
    "llama.cpp:baseline": {
        "repo": "ggml-org/llama.cpp",
        "github_url": "https://github.com/ggml-org/llama.cpp",
        "releases_url": "https://github.com/ggml-org/llama.cpp/releases",
    },
    "llama.cpp:llamAmpere": {
        "repo": "JakeATX/llamAmpere",
        "github_url": "https://github.com/JakeATX/llamAmpere",
        "releases_url": "https://github.com/JakeATX/llamAmpere/releases",
    },
    "llama.cpp:custom": {
        "repo": "ggml-org/llama.cpp",
        "github_url": "https://github.com/ggml-org/llama.cpp",
        "releases_url": "https://github.com/ggml-org/llama.cpp/releases",
    },
    "strata:baseline": {
        "repo": "niko1221/strata",
        "github_url": "https://github.com/niko1221/strata",
        "releases_url": "https://github.com/niko1221/strata/releases",
    },
    "strata:basalt": {
        "repo": "jesdga95/basalt",
        "github_url": "https://github.com/jesdga95/basalt",
        "releases_url": "https://github.com/jesdga95/basalt/releases",
    },
    "strata:basalt-ampere": {
        "repo": "dunkman/Basalt-Ampere",
        "github_url": "https://github.com/dunkman/Basalt-Ampere",
        "releases_url": "https://github.com/dunkman/Basalt-Ampere/releases",
    },
    "ninfer:official": {
        "repo": "n-infer/ninfer",
        "github_url": "https://github.com/n-infer/ninfer",
        "releases_url": "https://github.com/n-infer/ninfer/releases",
    },
    "ninfer:community": {
        "repo": "n-infer/ninfer",
        "github_url": "https://github.com/n-infer/ninfer",
        "releases_url": "https://github.com/n-infer/ninfer/releases",
    },
    "exllamav3:tabbyapi": {
        "repo": "theroyallab/tabbyAPI",
        "github_url": "https://github.com/theroyallab/tabbyAPI",
        "releases_url": "https://github.com/theroyallab/tabbyAPI/releases",
    },
}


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
        "router_meta": _UPSTREAM_REPOS["llama-swap"],
        "adapters": [
            {
                "component": f"{a.family}:{a.variant}",
                "family": a.family,
                "variant": a.variant,
                "supported_formats": list(getattr(a, "supported_formats", ())),
                "protocols": list(a.protocols),
                "lora_capability": a.lora_capability,
                "matches_hardware": a.matches_hardware(state.hardware),
                **_UPSTREAM_REPOS.get(
                    f"{a.family}:{a.variant}",
                    _UPSTREAM_REPOS.get(f"{a.family}:baseline", {}),
                ),
            }
            for a in state.registry.list_all()
        ],
    }


@router.post("/{component}/doctor")
async def run_engine_doctor(component: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    lock = state.config_store.load_upstream_lock()
    try:
        adapter = state.registry.get(component)
        binary_path = state.workspace.resolve_component_binary(lock, component)
    except Exception as exc:
        return {
            "component": component,
            "ok": False,
            "summary": f"Binary not installed: {exc}",
            "checks": [],
            "remediation": f"Install or pin {component} via chassis init or chassis update assess.",
        }
    res = await adapter.doctor(binary_path, state.hardware)
    return {
        "component": component,
        "ok": res.ok,
        "summary": res.summary,
        "checks": res.checks,
        "remediation": res.remediation,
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
