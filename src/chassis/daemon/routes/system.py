"""System settings, audit events, Model Families, Power Profiles, and router log streaming routes."""

from __future__ import annotations

import contextlib
import hashlib
import hmac as _hmac
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from chassis.core.models import (
    CompanionAsset,
    CompanionKind,
    ModelArtifact,
    ModelFamiliesConfig,
    ModelFamilyRecord,
    SettingsConfig,
)
from chassis.daemon.security import require_admin, require_scope_dep
from chassis.hardware.power import PowerControlError
from chassis.library.artifacts import infer_family_name, slugify_family_name

router = APIRouter(prefix="/api/v1", tags=["system"])


def _slugify_family_name(name: str) -> str:
    return slugify_family_name(name)


def _infer_family_name(artifact: ModelArtifact) -> str:
    """Derive a clean human-readable ModelFamily name using the shared canonical normalizer."""
    return infer_family_name(artifact)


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
        variants_objs = [artifact_map[aid] for aid in fam.artifact_ids if aid in artifact_map]
        variants = [v.model_dump(mode="json") for v in variants_objs]

        # Merge persisted family companions with auto-discovered variant companions
        merged_companions: list[dict[str, Any]] = [c.model_dump(mode="json") for c in fam.companions]
        seen_paths: set[str] = {str(c.path) for c in fam.companions}

        for v in variants_objs:
            raw_list = v.metadata.get("media_companions")
            candidates: list[dict[str, Any]] = list(raw_list) if isinstance(raw_list, list) else []
            if v.mmproj_path and not any(c.get("path") == v.mmproj_path for c in candidates):
                candidates.append(
                    {"kind": "mmproj", "name": Path(v.mmproj_path).name, "path": v.mmproj_path, "size_bytes": 0}
                )
            if v.drafter_path and not any(c.get("path") == v.drafter_path for c in candidates):
                candidates.append(
                    {"kind": "drafter", "name": Path(v.drafter_path).name, "path": v.drafter_path, "size_bytes": 0}
                )
            for item in candidates:
                cpath = str(item.get("path") or "")
                if not cpath or cpath in seen_paths:
                    continue
                seen_paths.add(cpath)
                cid = "auto-" + hashlib.sha256(cpath.encode("utf-8")).hexdigest()[:10]
                merged_companions.append(
                    {
                        "asset_id": cid,
                        "kind": item.get("kind", "mmproj"),
                        "name": item.get("name") or Path(cpath).name,
                        "path": cpath,
                        "size_bytes": int(item.get("size_bytes") or 0),
                        "sha256": None,
                        "hf_repo": fam.hf_repo,
                        "variant_ids": [],
                        "auto_discovered": True,
                    }
                )

        default_mmproj = fam.default_mmproj_path
        if not default_mmproj:
            for c in merged_companions:
                if c.get("kind") in {"mmproj", "vision"}:
                    default_mmproj = str(c["path"])
                    break

        has_vision = bool(default_mmproj) or any(
            bool(v.metadata.get("has_embedded_vision")) for v in variants_objs
        )
        has_audio = any(c.get("kind") == "audio" for c in merged_companions) or any(
            bool(v.metadata.get("has_embedded_audio")) for v in variants_objs
        )

        output.append(
            {
                **fam.model_dump(mode="json"),
                "default_mmproj_path": default_mmproj,
                "companions": merged_companions,
                "has_vision": has_vision,
                "has_audio": has_audio,
                "variants": variants,
            }
        )
    return output


class FamilyAssignRequest(BaseModel):
    artifact_id: str
    family_name: str | None = None
    hf_repo: str | None = None
    default_template_id: str | None = None


class CompanionAttachRequest(BaseModel):
    kind: CompanionKind = "mmproj"
    path: str
    name: str | None = None
    hf_repo: str | None = None
    variant_ids: list[str] = []
    set_as_default_mmproj: bool = True


class FamilyTagsUpdateRequest(BaseModel):
    tags: list[str] = []
    sync_existing: bool = True


class AuthSessionRequest(BaseModel):
    token: str | None = None


@router.post("/auth/session")
async def create_auth_session(request: Request, body: AuthSessionRequest | None = None) -> JSONResponse:
    state = request.app.state.chassis
    expected = state.secrets.get_daemon_token()
    candidate = (body.token if body else None) or ""
    if not candidate:
        auth = request.headers.get("authorization", "")
        candidate = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not expected or not _hmac.compare_digest(candidate, expected):
        raise HTTPException(status_code=401, detail="Invalid CHASSIS_DAEMON_TOKEN")
    resp = JSONResponse({"authenticated": True})
    resp.set_cookie("chassis_session", expected, httponly=True, samesite="strict", path="/")
    return resp


@router.get("/settings", dependencies=[Depends(require_admin)])
async def get_settings(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return state.config_store.load_settings().model_dump(mode="json")


@router.put("/settings", dependencies=[Depends(require_admin)])
async def update_settings(body: SettingsConfig, request: Request) -> dict[str, Any]:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot modify global settings")
    state = request.app.state.chassis
    existing = state.config_store.load_settings()
    updates: dict[str, Any] = {
        # Never allow HTTP callers to toggle local-admin python hooks
        "allow_engine_python_hooks": existing.allow_engine_python_hooks,
    }
    if "selected_engines" not in body.model_fields_set:
        updates["selected_engines"] = existing.selected_engines
    if "pending_downloads" not in body.model_fields_set:
        updates["pending_downloads"] = existing.pending_downloads
    body = body.model_copy(update=updates)
    state.config_store.save_settings(body)
    # Hot-reload live subsystems immediately in-place (no daemon restart required)
    state.apply_settings_change(existing, body)
    if existing.router_auth_enabled != body.router_auth_enabled:
        if body.router_auth_enabled is True and not state.workspace.auth_yaml.exists():
            state.secrets.ensure_router_admin_token()
            state.secrets.write_auth_keys([], include_admin=True)
        with contextlib.suppress(Exception):
            await state.apply_router_config(force=False)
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
            "require_remote_auth": body.require_remote_auth,
            "router_auth_enabled": body.router_auth_enabled,
        },
    )
    return body.model_dump(mode="json")


def _detect_local_ipv4s() -> list[str]:
    import socket

    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addr = str(info[4][0])
            if addr and not addr.startswith("127.") and addr not in ips:
                ips.append(addr)
    except OSError:
        pass
    return ips


class AdminTokenUpdateRequest(BaseModel):
    token: str | None = None
    generate: bool = False
    clear: bool = False


class RouterKeyCreateRequest(BaseModel):
    key: str | None = None


@router.get("/network/auth", dependencies=[Depends(require_admin)])
async def get_network_auth_status(request: Request) -> dict[str, Any]:
    from chassis.core.secrets import hash_api_key

    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    admin_token = state.secrets.get_secret("CHASSIS_ADMIN_TOKEN")
    router_admin = state.secrets.get_router_admin_token()
    router_admin_hash = hash_api_key(router_admin) if router_admin else None
    hashes = state.secrets.load_auth_keys()
    keys_info = [
        {
            "index": idx,
            "hash_prefix": h[:19],
            "is_internal_admin": bool(router_admin_hash and h == router_admin_hash),
        }
        for idx, h in enumerate(hashes, start=1)
    ]
    auth_file_exists = state.workspace.auth_yaml.exists()
    effective_router_auth = (
        bool(settings.router_auth_enabled) and auth_file_exists
        if settings.router_auth_enabled is not None
        else auth_file_exists
    )
    return {
        "admin_token_configured": bool(admin_token),
        "daemon_token_configured": bool(state.secrets.get_daemon_token()),
        "require_remote_auth": settings.require_remote_auth,
        "require_local_auth": settings.require_local_auth,
        "router_auth_enabled": effective_router_auth,
        "router_auth_setting": settings.router_auth_enabled,
        "router_auth_file_exists": auth_file_exists,
        "router_keys": keys_info,
        "local_ips": _detect_local_ipv4s(),
    }


@router.put("/network/admin-token", dependencies=[Depends(require_admin)])
async def update_network_admin_token(body: AdminTokenUpdateRequest, request: Request) -> dict[str, Any]:
    from chassis.core.secrets import generate_api_key

    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot modify admin tokens")
    state = request.app.state.chassis
    if body.clear:
        env_map = state.secrets.load_env()
        env_map.pop("CHASSIS_ADMIN_TOKEN", None)
        state.secrets.save_env(env_map)
        return {"admin_token_configured": False, "token": None}
    raw = generate_api_key("chs_admin") if body.generate else (body.token or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Provide a token, set generate=true, or clear=true")
    state.secrets.set_secret("CHASSIS_ADMIN_TOKEN", raw)
    return {"admin_token_configured": True, "token": raw if body.generate else None}


@router.post("/network/router-keys", dependencies=[Depends(require_admin)])
async def create_router_api_key(body: RouterKeyCreateRequest, request: Request) -> dict[str, Any]:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot modify router API keys")
    state = request.app.state.chassis
    custom = (body.key or "").strip() or None
    plaintext, hashed = state.secrets.add_router_api_key(custom)
    settings = state.config_store.load_settings()
    if settings.router_auth_enabled is False:
        updated = settings.model_copy(update={"router_auth_enabled": True})
        state.config_store.save_settings(updated)
    with contextlib.suppress(Exception):
        await state.apply_router_config(force=False)
    return {"key": plaintext, "hash_prefix": hashed[:19]}


@router.delete("/network/router-keys/{hash_prefix}", dependencies=[Depends(require_admin)])
async def delete_router_api_key(hash_prefix: str, request: Request) -> dict[str, Any]:
    from chassis.core.secrets import hash_api_key

    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot modify router API keys")
    state = request.app.state.chassis
    router_admin = state.secrets.get_router_admin_token()
    router_admin_hash = hash_api_key(router_admin) if router_admin else None
    hashes = state.secrets.load_auth_keys()
    remaining = [
        h for h in hashes
        if not (h.startswith(hash_prefix) and h != router_admin_hash)
    ]
    if len(remaining) == len(hashes):
        raise HTTPException(status_code=404, detail="Matching client API key not found")
    state.secrets.write_auth_keys(remaining, include_admin=True)
    with contextlib.suppress(Exception):
        await state.apply_router_config(force=False)
    return {"deleted": hash_prefix, "remaining_count": len(remaining)}


@router.get("/audit", dependencies=[Depends(require_admin)])
async def list_audit_events(
    request: Request,
    category: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    state = request.app.state.chassis
    bounded = max(1, min(int(limit), 500))
    events = await state.audit_repo.list_events(category=category, limit=bounded)
    return {"events": events}


@router.get("/system/status", dependencies=[Depends(require_admin)])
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


@router.post(
    "/power/profiles/{profile_id}/activate",
    dependencies=[Depends(require_scope_dep("power:write"))],
)
async def activate_power_profile(profile_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    profile = next((p for p in settings.power_profiles if p.id == profile_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Power profile {profile_id!r} not found")

    applied: list[dict[str, Any]] = []
    if profile.limits_w and settings.power_enabled and state.power_controller.enabled:
        try:
            results = await state.power_controller.apply_power_limits(
                state.hardware,
                profile.limits_w,
                psu_cap_w=settings.power_psu_cap_w,
                record_recovery=False,
            )
            applied = [asdict(res) for res in results.values()]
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


@router.get("/families", dependencies=[Depends(require_admin)])
async def list_model_families(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    saved = state.config_store.load_model_families()
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(saved, artifacts)}


@router.put("/families", dependencies=[Depends(require_admin)])
async def save_model_families(body: ModelFamiliesConfig, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    state.config_store.save_model_families(body)
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(body, artifacts)}


@router.post("/families/{family_id}/assign", dependencies=[Depends(require_admin)])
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


@router.get("/artifacts/media", dependencies=[Depends(require_admin)])
async def list_discovered_media_companions(request: Request) -> dict[str, Any]:
    """List standalone companion files discovered across model roots."""
    state = request.app.state.chassis
    return {"media": state.artifact_registry.scan_media_companions()}


@router.post(
    "/families/{family_id}/companions",
    status_code=201,
    dependencies=[Depends(require_admin)],
)
async def attach_family_companion(
    family_id: str,
    body: CompanionAttachRequest,
    request: Request,
) -> dict[str, Any]:
    """Attach a companion file to a Model Family (or specific variants)."""
    state = request.app.state.chassis
    resolved_path = Path(body.path).expanduser().resolve()
    if not resolved_path.exists():
        raise HTTPException(status_code=400, detail=f"Companion file not found: {resolved_path}")

    saved = state.config_store.load_model_families()
    artifacts = state.artifact_registry.list_artifacts()
    target = next((f for f in saved.families if f.family_id == family_id), None)

    if target is None:
        # Materialize inferred family so companions persist cleanly in config/model_families.json
        inferred = next(
            (f for f in resolve_families_with_artifacts(saved, artifacts) if f["family_id"] == family_id),
            None,
        )
        target = ModelFamilyRecord(
            family_id=family_id,
            name=inferred["name"] if inferred else family_id,
            origin=inferred["origin"] if inferred else "",
            hf_repo=inferred.get("hf_repo") if inferred else None,
            arch=inferred.get("arch") if inferred else None,
            artifact_ids=list(inferred["artifact_ids"]) if inferred else [],
        )
        saved.families.append(target)

    asset_id = f"{body.kind}-{hashlib.sha256(str(resolved_path).encode('utf-8')).hexdigest()[:10]}"
    size_bytes = resolved_path.stat().st_size if resolved_path.is_file() else 0
    asset = CompanionAsset(
        asset_id=asset_id,
        kind=body.kind,
        name=body.name or resolved_path.name,
        path=str(resolved_path),
        size_bytes=size_bytes,
        hf_repo=body.hf_repo or target.hf_repo,
        variant_ids=list(body.variant_ids),
    )

    target.companions = [c for c in target.companions if c.asset_id != asset_id and c.path != str(resolved_path)]
    target.companions.append(asset)
    if body.kind in {"mmproj", "vision"} and (body.set_as_default_mmproj or not target.default_mmproj_path):
        target.default_mmproj_path = str(resolved_path)

    state.config_store.save_model_families(saved)
    return {"families": resolve_families_with_artifacts(saved, artifacts), "companion": asset.model_dump(mode="json")}


@router.delete(
    "/families/{family_id}/companions/{asset_id}",
    dependencies=[Depends(require_admin)],
)
async def detach_family_companion(
    family_id: str,
    asset_id: str,
    request: Request,
) -> dict[str, Any]:
    state = request.app.state.chassis
    saved = state.config_store.load_model_families()
    target = next((f for f in saved.families if f.family_id == family_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Model family {family_id!r} not found")

    removed_paths = {c.path for c in target.companions if c.asset_id == asset_id}
    target.companions = [c for c in target.companions if c.asset_id != asset_id]
    if target.default_mmproj_path in removed_paths:
        next_mmproj = next((c.path for c in target.companions if c.kind in {"mmproj", "vision"}), None)
        target.default_mmproj_path = next_mmproj

    state.config_store.save_model_families(saved)
    artifacts = state.artifact_registry.list_artifacts()
    return {"families": resolve_families_with_artifacts(saved, artifacts), "deleted": True}


@router.put(
    "/families/{family_id}/tags",
    dependencies=[Depends(require_admin)],
)
async def update_family_tags(
    family_id: str,
    body: FamilyTagsUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    """Update default tags for a Model Family and optionally sync additions/removals to its configs."""
    state = request.app.state.chassis
    saved = state.config_store.load_model_families()
    artifacts = state.artifact_registry.list_artifacts()
    resolved = resolve_families_with_artifacts(saved, artifacts)
    resolved_fam = next((f for f in resolved if f["family_id"] == family_id), None)
    target = next((f for f in saved.families if f.family_id == family_id), None)

    if target is None:
        if resolved_fam is None:
            raise HTTPException(status_code=404, detail=f"Model family {family_id!r} not found")
        target = ModelFamilyRecord(
            family_id=family_id,
            name=resolved_fam["name"],
            origin=resolved_fam.get("origin", ""),
            hf_repo=resolved_fam.get("hf_repo"),
            arch=resolved_fam.get("arch"),
            artifact_ids=list(resolved_fam.get("artifact_ids", [])),
        )
        saved.families.append(target)

    old_tags = list(target.default_tags)
    old_lower = {t.lower() for t in old_tags}

    normalized: list[str] = []
    seen_new: set[str] = set()
    for raw in body.tags:
        tag = str(raw).strip()
        if tag and tag.lower() not in seen_new:
            seen_new.add(tag.lower())
            normalized.append(tag)

    added = [t for t in normalized if t.lower() not in old_lower]
    removed_lower = {t.lower() for t in old_tags if t.lower() not in seen_new}

    target.default_tags = normalized
    state.config_store.save_model_families(saved)

    updated_config_ids: list[str] = []
    if body.sync_existing and (added or removed_lower):
        family_artifact_ids = set(target.artifact_ids)
        if resolved_fam:
            family_artifact_ids.update(resolved_fam.get("artifact_ids", []))
        for cfg in state.config_store.list_configs():
            if cfg.artifact_id not in family_artifact_ids:
                continue
            next_tags = [t for t in cfg.tags if t.lower() not in removed_lower]
            existing_lower = {t.lower() for t in next_tags}
            for tag in added:
                if tag.lower() not in existing_lower:
                    next_tags.append(tag)
                    existing_lower.add(tag.lower())
            if next_tags != cfg.tags:
                cfg.tags = next_tags
                state.config_store.save_config(cfg)
                updated_config_ids.append(cfg.config_id)
        if updated_config_ids:
            if hasattr(state.telemetry, "invalidate_configs_cache"):
                state.telemetry.invalidate_configs_cache()
            with contextlib.suppress(Exception):
                await state.apply_router_config(force=False)

    return {
        "families": resolve_families_with_artifacts(saved, artifacts),
        "updated_config_ids": updated_config_ids,
    }


@router.get("/router/logs/stream", dependencies=[Depends(require_admin)])
async def stream_router_logs(request: Request) -> StreamingResponse:
    """Stream live llama-swap `/logs/stream` output (with graceful fallback to local log tail)."""
    state = request.app.state.chassis
    base_url = state.router_client.base_url.rstrip("/")
    headers = state.router_client._headers()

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
