"""Library routes: artifacts, external roots, chat templates, LoRAs, HF browser/downloader, and EgressWatchdog."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from chassis.daemon.security import require_admin
from chassis.library.hf_downloader import DownloadJobManager, load_starter_models
from chassis.library.templates import validate_template_dialect

router = APIRouter(
    prefix="/api/v1",
    tags=["library"],
    dependencies=[Depends(require_admin)],
)


class ExternalRootRequest(BaseModel):
    path: str


class TemplateImportRequest(BaseModel):
    template_id: str | None = None
    family_id: str | None = None
    jinja_source: str | None = None
    local_path: str | None = None
    hf_repo: str | None = None
    filename: str = "chat_template.jinja"
    strict: bool = True


class TemplateValidateRequest(BaseModel):
    jinja_source: str


class LoraImportRequest(BaseModel):
    path: str
    lora_id: str | None = None
    copy_into_workspace: bool = True


class HfTokenRequest(BaseModel):
    token: str


class HfDownloadRequest(BaseModel):
    repo_id: str
    filename: str | None = None
    include_patterns: list[str] | None = None
    family_slug: str | None = None
    variant_slug: str | None = None
    expected_sha256: str | None = None


def _get_download_manager(state: Any) -> DownloadJobManager:
    """Return the typed DownloadJobManager owned by DaemonState."""
    return state.download_manager


# ---------------------------------------------------------------------------
# Model Artifacts & Zero-Copy External Roots
# ---------------------------------------------------------------------------


@router.get("/artifacts")
async def list_artifacts(request: Request, rescan: bool = False) -> dict[str, Any]:
    state = request.app.state.chassis
    artifacts = await asyncio.to_thread(state.artifact_registry.list_artifacts, rescan=rescan)
    return {
        "roots": state.artifact_registry.list_roots(),
        "artifacts": [a.model_dump(mode="json") for a in artifacts],
    }


@router.post("/artifacts/scan")
async def scan_artifacts(request: Request, compute_sha256: bool = False) -> dict[str, Any]:
    state = request.app.state.chassis
    artifacts = await asyncio.to_thread(
        state.artifact_registry.scan, compute_sha256=compute_sha256
    )
    return {"count": len(artifacts), "artifacts": [a.model_dump(mode="json") for a in artifacts]}


@router.post("/artifacts/roots")
async def add_external_root(body: ExternalRootRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        roots = state.artifact_registry.add_external_root(body.path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"external_model_roots": roots}


@router.delete("/artifacts/roots")
async def remove_external_root(body: ExternalRootRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    roots = state.artifact_registry.remove_external_root(body.path)
    return {"external_model_roots": roots}


# ---------------------------------------------------------------------------
# Versioned Chat Templates
# ---------------------------------------------------------------------------


@router.get("/templates")
async def list_templates(request: Request, family_id: str | None = None) -> list[dict[str, Any]]:
    state = request.app.state.chassis
    return [t.model_dump(mode="json") for t in state.template_registry.list_templates(family_id=family_id)]


@router.post("/templates/validate")
async def validate_template(body: TemplateValidateRequest) -> dict[str, Any]:
    return validate_template_dialect(body.jinja_source).model_dump(mode="json")


@router.post("/templates", status_code=201)
async def import_template(body: TemplateImportRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        if body.jinja_source is not None:
            if not body.template_id:
                raise HTTPException(status_code=400, detail="template_id required for inline source")
            rec = state.template_registry.register_source(
                body.template_id,
                body.jinja_source,
                source="api:inline",
                family_id=body.family_id,
                strict=body.strict,
            )
        elif body.local_path is not None:
            rec = state.template_registry.import_local(
                Path(body.local_path),
                template_id=body.template_id,
                family_id=body.family_id,
                strict=body.strict,
            )
        elif body.hf_repo is not None:
            proxy_url = state.egress_watchdog.proxy_url if state.egress_watchdog.bound_port else None
            rec = await state.template_registry.import_from_hf(
                body.hf_repo,
                filename=body.filename,
                template_id=body.template_id,
                family_id=body.family_id,
                hf_token=state.hf_client.get_token(),
                proxy_url=proxy_url,
                strict=body.strict,
            )
        else:
            raise HTTPException(status_code=400, detail="Provide jinja_source, local_path, or hf_repo")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return rec.model_dump(mode="json")


@router.delete("/templates/{template_id}")
async def delete_template(template_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        deleted = state.template_registry.delete_template(template_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Template {template_id!r} not found")
    return {"deleted": True, "template_id": template_id}


# ---------------------------------------------------------------------------
# Typed LoRA Registry
# ---------------------------------------------------------------------------


@router.get("/loras")
async def list_loras(
    request: Request,
    artifact_id: str | None = None,
    engine_component: str | None = None,
) -> list[dict[str, Any]]:
    state = request.app.state.chassis
    if artifact_id and engine_component:
        art = state.artifact_registry.get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Artifact {artifact_id!r} not found")
        try:
            adapter = state.registry.get(engine_component)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        loras = state.lora_registry.compatible_for(art, adapter)
    else:
        loras = state.lora_registry.list_loras()
    return [lora.model_dump(mode="json") for lora in loras]


@router.post("/loras", status_code=201)
async def import_lora(body: LoraImportRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        rec = state.lora_registry.import_local(
            Path(body.path),
            lora_id=body.lora_id,
            copy_into_workspace=body.copy_into_workspace,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return rec.model_dump(mode="json")


@router.delete("/loras/{lora_id}")
async def delete_lora(lora_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        deleted = state.lora_registry.delete_lora(lora_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"LoRA {lora_id!r} not found")
    return {"deleted": True, "lora_id": lora_id}


# ---------------------------------------------------------------------------
# Hugging Face Browser, Fast Downloader, Starter Catalog & EgressWatchdog
# ---------------------------------------------------------------------------


@router.get("/starter-models")
async def get_starter_models(request: Request, filter_to_hardware: bool = False) -> dict[str, Any]:
    state = request.app.state.chassis
    if filter_to_hardware and state.hardware.gpus:
        max_vram = sum(g.vram_usable_mib for g in state.hardware.gpus)
        max_ram = state.hardware.host_memory.ram_usable_mib
        models = load_starter_models(max_vram_mib=max_vram, max_ram_mib=max_ram)
    else:
        models = load_starter_models()
    return {"models": models}


@router.get("/hf/token/status")
async def hf_token_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return {"configured": state.hf_client.has_token()}


@router.post("/hf/token")
async def set_hf_token(body: HfTokenRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    if not body.token.strip():
        raise HTTPException(status_code=400, detail="Token must not be empty")
    try:
        state.hf_client.save_token(body.token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await state.audit_repo.record(
        category="auth",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="hf_token_updated",
    )
    return {"configured": True}


@router.get("/hf/search")
async def search_hf_models(request: Request, q: str, limit: int = 20) -> dict[str, Any]:
    state = request.app.state.chassis
    results = await state.hf_client.search_models(q, limit=limit)
    return {"results": results}


@router.get("/hf/repos/{owner}/{repo}/files")
async def list_hf_repo_files(owner: str, repo: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    files = await state.hf_client.list_repo_files(f"{owner}/{repo}")
    return {"repo_id": f"{owner}/{repo}", "files": files}


@router.post("/downloads/hf", status_code=202)
async def download_hf_file(body: HfDownloadRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    mgr = _get_download_manager(state)
    try:
        job = mgr.submit(
            repo_id=body.repo_id,
            filename=body.filename,
            include_patterns=body.include_patterns,
            family_slug=body.family_slug,
            variant_slug=body.variant_slug,
            expected_sha256=body.expected_sha256,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return job.to_dict()


@router.get("/downloads")
async def list_downloads(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    mgr = _get_download_manager(state)
    return {"downloads": [j.to_dict() for j in mgr.list_jobs()]}


@router.get("/downloads/{job_id}")
async def get_download(job_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    mgr = _get_download_manager(state)
    job = mgr.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Download job {job_id!r} not found")
    return job.to_dict()


@router.delete("/downloads/{job_id}")
async def delete_download(job_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    mgr = _get_download_manager(state)
    result = await mgr.cancel_or_remove(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Download job {job_id!r} not found")
    job, was_cancelled = result
    return {"deleted": True, "cancelled": was_cancelled, **job.to_dict()}


@router.get("/egress/events")
async def list_egress_events(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    db_events = await state.audit_repo.list_events(category="egress", limit=100)
    return {
        "proxy_url": state.egress_watchdog.proxy_url if state.egress_watchdog.bound_port else None,
        "allowlist": list(state.egress_watchdog.allowlist),
        "recent": [asdict(ev) for ev in state.egress_watchdog.recent_events],
        "audit": db_events,
    }
