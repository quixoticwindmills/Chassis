"""System settings, audit events, Model Families, Power Profiles, and router log streaming routes."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from chassis.core.models import (
    ModelArtifact,
    ModelFamiliesConfig,
    ModelFamilyRecord,
    SettingsConfig,
)
from chassis.daemon.security import require_scope
from chassis.hardware.power import PowerControlError

router = APIRouter(prefix="/api/v1", tags=["system"])


def _slugify_family_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "model-family"


def _infer_family_name(artifact: ModelArtifact) -> str:
    """Derive a clean human-readable ModelFamily name from artifact metadata or filename."""
    base = artifact.metadata.get("base_model") or artifact.metadata.get("general.name")
    if isinstance(base, str) and base.strip():
        return base.strip().split("/")[-1]
    stem = re.sub(r"\.(gguf|basalt|ninfer)$", "", artifact.name, flags=re.IGNORECASE)
    # Strip trailing quantization tags like -Q6_K, -Q4_K_M, -NVFP4, -EXL3-4.5bpw
    cleaned = re.sub(
        r"[-_](?:i?q\d(?:_[0-9a-z]+)*|f16|bf16|fp8|nvfp4|exl3(?:[-_][0-9.]+bpw)?|int[48])$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return cleaned.replace("_", " ").strip() or stem


def resolve_families_with_artifacts(
    saved: ModelFamiliesConfig,
    artifacts: list[ModelArtifact],
) -> list[dict[str, Any]]:
    """Merge persisted ModelFamily mappings with auto-inferred families for unmapped artifacts."""
    artifact_map = {a.artifact_id: a for a in artifacts}
    assigned: set[str] = set()
    families: list[ModelFamilyRecord] = []

    for rec in saved.families:
        valid_ids = [aid for aid in rec.artifact_ids if aid in artifact_map]
        assigned.update(valid_ids)
        families.append(rec.model_copy(update={"artifact_ids": valid_ids}))

    inferred_groups: dict[str, ModelFamilyRecord] = {}
    for art in artifacts:
        if art.artifact_id in assigned:
            continue
        fam_name = _infer_family_name(art)
        fam_id = _slugify_family_name(fam_name)
        existing = next((f for f in families if f.family_id == fam_id), None)
        if existing is not None:
            existing.artifact_ids.append(art.artifact_id)
            continue
        if fam_id not in inferred_groups:
            hf_repo = art.metadata.get("hf_repo") if isinstance(art.metadata.get("hf_repo"), str) else None
            inferred_groups[fam_id] = ModelFamilyRecord(
                family_id=fam_id,
                name=fam_name,
                origin=f"{hf_repo} (auto-inferred)" if hf_repo else "Local artifact (auto-inferred)",
                hf_repo=hf_repo,
                arch=art.arch,
                artifact_ids=[],
            )
        inferred_groups[fam_id].artifact_ids.append(art.artifact_id)

    all_families = [*families, *inferred_groups.values()]
    output: list[dict[str, Any]] = []
    for fam in all_families:
        variants = [
            artifact_map[aid].model_dump(mode="json")
            for aid in fam.artifact_ids
            if aid in artifact_map
        ]
        output.append({**fam.model_dump(mode="json"), "variants": variants})
    return output


class FamilyAssignRequest(BaseModel):
    artifact_id: str
    family_name: str | None = None
    hf_repo: str | None = None
    default_template_id: str | None = None


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return state.config_store.load_settings().model_dump(mode="json")


@router.put("/settings")
async def update_settings(body: SettingsConfig, request: Request) -> dict[str, Any]:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot modify global settings")
    state = request.app.state.chassis
    state.config_store.save_settings(body)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="settings_updated",
        details={
            "ui_theme": body.ui_theme,
            "power_enabled": body.power_enabled,
            "sandbox_default": body.sandbox_default,
            "lan_enabled": body.lan_enabled,
            "tailscale_enabled": body.tailscale_enabled,
        },
    )
    return body.model_dump(mode="json")


@router.get("/audit")
async def list_audit_events(
    request: Request,
    category: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    state = request.app.state.chassis
    bounded = max(1, min(int(limit), 500))
    events = await state.audit_repo.list_events(category=category, limit=bounded)
    return {"events": events}


@router.get("/system/status")
async def get_system_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    return {
        "power_enabled": settings.power_enabled and state.power_controller.enabled,
        "power_setting_enabled": settings.power_enabled,
        "active_power_profile": settings.active_power_profile,
        "boot_drift": asdict(state.boot_drift_report) if state.boot_drift_report is not None else None,
        "boot_recovery": asdict(state.boot_recovery_report) if state.boot_recovery_report is not None else None,
        "egress_proxy_url": state.hf_client.proxy_url,
    }


@router.post("/power/profiles/{profile_id}/activate")
async def activate_power_profile(profile_id: str, request: Request) -> dict[str, Any]:
    require_scope(request, "power:write")
    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    profile = next((p for p in settings.power_profiles if p.id == profile_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Power profile {profile_id!r} not found")

    applied: list[dict[str, Any]] = []
    if profile.limits_w and settings.power_enabled and state.power_controller.enabled:
        for pci_id, watts in profile.limits_w.items():
            try:
                res = await state.power_controller.set_power_limit(
                    state.hardware,
                    pci_id,
                    watts,
                    psu_cap_w=settings.power_psu_cap_w,
                )
                applied.append(asdict(res))
            except PowerControlError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings.active_power_profile = profile_id
    state.config_store.save_settings(settings)
    await state.audit_repo.record(
        category="power",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="power_profile_activated",
        target=profile_id,
        details={"applied": applied, "limits_w": profile.limits_w},
    )
    return {
        "active_power_profile": profile_id,
        "applied": applied,
    }


@router.get("/families")
async def list_model_families(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    saved = state.config_store.load_model_families()
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(saved, artifacts)}


@router.put("/families")
async def save_model_families(body: ModelFamiliesConfig, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    state.config_store.save_model_families(body)
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(body, artifacts)}


@router.post("/families/{family_id}/assign")
async def assign_artifact_to_family(
    family_id: str,
    body: FamilyAssignRequest,
    request: Request,
) -> dict[str, Any]:
    state = request.app.state.chassis
    saved = state.config_store.load_model_families()

    # Remove artifact from any prior family
    for fam in saved.families:
        if body.artifact_id in fam.artifact_ids:
            fam.artifact_ids = [aid for aid in fam.artifact_ids if aid != body.artifact_id]

    target = next((f for f in saved.families if f.family_id == family_id), None)
    if target is None:
        target = ModelFamilyRecord(
            family_id=family_id,
            name=body.family_name or family_id,
            hf_repo=body.hf_repo,
            default_template_id=body.default_template_id,
            artifact_ids=[body.artifact_id],
        )
        saved.families.append(target)
    else:
        if body.artifact_id not in target.artifact_ids:
            target.artifact_ids.append(body.artifact_id)
        if body.family_name:
            target.name = body.family_name
        if body.hf_repo is not None:
            target.hf_repo = body.hf_repo
        if body.default_template_id is not None:
            target.default_template_id = body.default_template_id

    state.config_store.save_model_families(saved)
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(saved, artifacts)}


@router.get("/router/logs/stream")
async def stream_router_logs(request: Request) -> StreamingResponse:
    """Stream live llama-swap `/logs/stream` output (with graceful fallback to local log tail)."""
    state = request.app.state.chassis
    base_url = state.router_client.base_url.rstrip("/")
    headers: dict[str, str] = {}
    if state.router_client.api_key:
        headers["Authorization"] = f"Bearer {state.router_client.api_key}"

    async def _gen():
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(connect=3.0, read=None, write=5.0, pool=5.0)) as client,
                client.stream("GET", f"{base_url}/logs/stream", headers=headers) as resp,
            ):
                if resp.status_code == 200:
                    async for chunk in resp.aiter_text():
                        if chunk:
                            yield chunk
                    return
        except Exception:
            pass

        # Fallback: emit tail of local llama-swap.log if router isn't live yet
        log_file = state.router_lifecycle.log_file
        if log_file.exists():
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
            yield "\n".join(lines) + "\n"
        else:
            yield "[chassis] Router log stream idle (llama-swap not currently connected).\n"

    return StreamingResponse(_gen(), media_type="text/plain; charset=utf-8")
