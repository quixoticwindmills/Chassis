"""Canonical `/api/v1/engines/*` routes for manifest inspection, per-GPU compatibility, validation, doctor, provisioning, and hot-reload."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import asdict
from typing import Any

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from chassis.core.models import utc_now_iso
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.daemon.security import require_admin
from chassis.engines.declarative import (
    check_runtime_prereqs,
    evaluate_compatibility,
    validate_manifest_expressions,
)
from chassis.engines.manifest import (
    EngineManifest,
    ManifestLoadError,
    export_engine_manifest_json_schema,
    load_builtin_raw_manifests,
    load_user_raw_manifests,
    resolve_engine_manifests,
)
from chassis.engines.provisioner import EngineProvisioner

router = APIRouter(
    prefix="/api/v1/engines",
    tags=["engines"],
    dependencies=[Depends(require_admin)],
)

_VARIANT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _reject_plugin_token(request: Request, action: str) -> None:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin tokens are not permitted to {action}; local admin access required.",
        )


def _repo_meta(repo: str | None) -> dict[str, str]:
    if not repo:
        return {}
    return {
        "repo": repo,
        "github_url": f"https://github.com/{repo}",
        "releases_url": f"https://github.com/{repo}/releases",
    }


def serialize_engine_summary(state: Any, engine_id: str) -> dict[str, Any]:
    manifest = state.registry.get_manifest(engine_id)
    adapter = state.registry.get(engine_id)
    lock = state.config_store.load_upstream_lock()
    comp_lock = lock.components.get(engine_id)
    hw_match = adapter.matches_hardware(state.hardware)
    prereq_warnings = check_runtime_prereqs(manifest, state.hardware)
    installed = bool(comp_lock and (comp_lock.active_version or comp_lock.local_binary))

    return {
        "id": manifest.id,
        "component": manifest.id,
        "family": manifest.family,
        "variant": manifest.variant,
        "display_name": manifest.display_name,
        "description": manifest.description,
        "tier": manifest.tier,
        "extends": manifest.extends,
        "default_on_match": manifest.default_on_match,
        "priority": manifest.priority,
        "supported_formats": [a.format for a in manifest.accepts],
        "accepts": [a.model_dump(mode="json") for a in manifest.accepts],
        "protocols": list(manifest.serving.protocols),
        "check_endpoint": manifest.serving.check_endpoint,
        "startup_timeout_s": manifest.serving.startup_timeout_s,
        "has_reasoning": manifest.launch.reasoning_map is not None,
        "exclusive_gpu_pool_default": manifest.serving.exclusive_gpu_pool_default,
        "lora_capability": manifest.serving.lora_capability,
        "lora_routing_mode": manifest.serving.lora_routing_mode,
        "hardware": manifest.hardware.model_dump(mode="json"),
        "runtime_prereqs": manifest.runtime_prereqs.model_dump(mode="json"),
        "memory": manifest.memory.model_dump(mode="json"),
        "tuning_knobs": [k.model_dump(mode="json") for k in manifest.tuning_knobs],
        "matches_hardware": hw_match,
        "prereq_warnings": prereq_warnings,
        "installed": installed,
        "active_version": comp_lock.active_version if comp_lock else None,
        "local_binary": comp_lock.local_binary if comp_lock else None,
        "sources": state.registry.get_sources(engine_id),
        **_repo_meta(manifest.provisioning.repo),
    }


async def run_component_doctor(state: Any, component: str) -> dict[str, Any]:
    """Shared doctor service used by both `/api/v1/engines/{id}/doctor` and `/api/v1/updates/{id}/doctor`."""
    lock = state.config_store.load_upstream_lock()
    try:
        adapter = state.registry.get(component)
        binary_path = state.workspace.resolve_component_binary(lock, component)
    except Exception as exc:
        return {
            "component": component,
            "ok": False,
            "healthy": False,
            "summary": f"Binary not installed: {exc}",
            "checks": [],
            "remediation": f"Install or pin {component} via chassis engine install or chassis update assess.",
        }
    res = await adapter.doctor(binary_path, state.hardware)
    remediations = [c.remediation for c in res.checks if not c.passed and c.remediation]
    return {
        "component": component,
        "ok": res.healthy,
        "healthy": res.healthy,
        "summary": res.summary,
        "checks": [c.model_dump(mode="json") for c in res.checks],
        "remediation": "; ".join(remediations) if remediations else None,
    }


class CompatibilityRequest(BaseModel):
    artifact_id: str
    engine_ids: list[str] | None = None
    target_pools: list[str] | None = None


class ManifestValidateRequest(BaseModel):
    yaml_content: str


class EngineForkRequest(BaseModel):
    new_variant: str = Field(min_length=1, max_length=64)
    display_name: str | None = None
    description: str | None = None
    priority: int | None = None
    repo: str | None = None


class EngineInstallRequest(BaseModel):
    existing_binary: str | None = None


class CustomEngineManifestRequest(BaseModel):
    yaml_content: str | None = None
    manifest: dict[str, Any] | None = None


def _get_install_jobs(state: Any) -> dict[str, dict[str, Any]]:
    jobs = getattr(state, "_engine_install_jobs", None)
    if jobs is None:
        jobs = {}
        state._engine_install_jobs = jobs
    return jobs


def _get_install_tasks(state: Any) -> dict[str, asyncio.Task[None]]:
    tasks = getattr(state, "_engine_install_tasks", None)
    if tasks is None:
        tasks = {}
        state._engine_install_tasks = tasks
    return tasks


def _resolve_custom_manifest_path(state: Any, engine_id: str) -> tuple[str, str, Any]:
    if ":" in engine_id:
        parts = engine_id.split(":", 1)
        family_raw, variant_raw = parts[0], parts[1]
    else:
        family_raw, variant_raw = engine_id, "default"
    try:
        family = validate_safe_segment(family_raw, field_name="engine family", allow_dot_inside=True)
        variant = validate_safe_segment(variant_raw, field_name="engine variant", allow_dot_inside=True)
        target_file = safe_resolve_under(
            state.workspace.engines_dir, family, f"{variant}.yaml", allow_self=False
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return family, variant, target_file


@router.get("")
async def list_engines(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    manifests = sorted(
        state.registry.list_manifests(),
        key=lambda m: (m.family, -m.priority, m.variant),
    )
    engines = [serialize_engine_summary(state, m.id) for m in manifests]
    return {
        "engines": engines,
        "router_meta": _repo_meta(state.registry.get_repo("llama-swap")),
        "default_for_hardware": state.registry.default_engines_for_hardware(state.hardware),
    }


@router.get("/schema")
async def get_engine_manifest_schema() -> dict[str, Any]:
    return export_engine_manifest_json_schema()


@router.post("/compatibility")
async def check_engine_compatibility(body: CompatibilityRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    artifact = state.artifact_registry.get_artifact(body.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {body.artifact_id!r} not found")

    target_gpus = None
    if body.target_pools:
        pool_set = set(body.target_pools)
        target_gpus = [g for g in state.hardware.gpus if g.pool in pool_set]

    manifests = (
        [state.registry.get_manifest(eid) for eid in body.engine_ids]
        if body.engine_ids
        else state.registry.list_manifests()
    )
    results = [
        evaluate_compatibility(m, artifact, state.hardware, target_gpus=target_gpus)
        for m in manifests
    ]
    results.sort(key=lambda r: (-r.rank_score, r.engine_id))
    return {
        "artifact_id": artifact.artifact_id,
        "format": artifact.format,
        "quant_scheme": artifact.quant_scheme or artifact.quant,
        "results": [asdict(r) for r in results],
    }


@router.post("/validate")
async def validate_engine_manifest(body: ManifestValidateRequest, request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "validate engine manifests")
    state = request.app.state.chassis
    try:
        parsed = yaml.safe_load(body.yaml_content)
    except yaml.YAMLError as exc:
        return {"valid": False, "errors": [f"YAML syntax error: {exc}"]}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("id"), str):
        return {"valid": False, "errors": ["Manifest must be a YAML mapping with string 'id'"]}
    if isinstance(parsed.get("launch"), dict) and parsed["launch"].get("python_hook"):
        return {
            "valid": False,
            "errors": ["python_hook cannot be configured over HTTP; edit local config/engines.d/ directly."],
        }

    _, builtin_engines = load_builtin_raw_manifests()
    user_engines = load_user_raw_manifests(state.workspace.engines_dir)
    mid = parsed["id"]
    user_engines[mid] = (parsed, "<inline-validate>")

    try:
        resolved, _ = resolve_engine_manifests(builtin_engines, user_engines)
    except ManifestLoadError as exc:
        return {"valid": False, "errors": [str(exc)]}

    manifest = resolved[mid]
    expr_errors = validate_manifest_expressions(manifest)
    if expr_errors:
        return {"valid": False, "errors": expr_errors}
    return {
        "valid": True,
        "id": manifest.id,
        "resolved": manifest.model_dump(mode="json"),
        "errors": [],
    }


@router.post("/reload")
async def reload_engines(request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "reload engine manifests")
    state = request.app.state.chassis
    try:
        state.registry.reload()
        if hasattr(state.artifact_registry, "refresh_detectors"):
            state.artifact_registry.refresh_detectors(state.registry)
    except ManifestLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "reloaded": True,
        "count": len(state.registry.list_manifests()),
        "engines": [m.id for m in state.registry.list_manifests()],
    }


@router.get("/jobs")
async def list_engine_install_jobs(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    jobs = _get_install_jobs(state)
    items = sorted(jobs.values(), key=lambda j: j["created_at"], reverse=True)
    return {"jobs": items}


@router.get("/jobs/{job_id}")
async def get_engine_install_job(job_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    jobs = _get_install_jobs(state)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Install job {job_id!r} not found")
    return job


@router.put("/custom/{engine_id:path}")
async def upsert_custom_engine(
    engine_id: str,
    body: CustomEngineManifestRequest,
    request: Request,
) -> dict[str, Any]:
    _reject_plugin_token(request, "create or update custom engine manifests")
    state = request.app.state.chassis
    _, _, target_file = _resolve_custom_manifest_path(state, engine_id)

    if body.yaml_content is not None:
        try:
            parsed = yaml.safe_load(body.yaml_content)
        except yaml.YAMLError as exc:
            raise HTTPException(status_code=400, detail=f"YAML syntax error: {exc}") from exc
    elif body.manifest is not None:
        parsed = dict(body.manifest)
    else:
        raise HTTPException(status_code=400, detail="Provide either 'yaml_content' or 'manifest'.")

    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Manifest must be a YAML/JSON mapping.")
    if parsed.get("id") and parsed.get("id") != engine_id:
        raise HTTPException(
            status_code=400,
            detail=f"Manifest id {parsed.get('id')!r} does not match path engine_id {engine_id!r}",
        )
    parsed["id"] = engine_id
    parsed.setdefault("schema_version", 1)
    parsed.setdefault("tier", "user")

    if isinstance(parsed.get("launch"), dict) and parsed["launch"].get("python_hook"):
        raise HTTPException(
            status_code=400,
            detail="python_hook cannot be configured over HTTP; edit local config/engines.d/ directly.",
        )

    _, builtin_engines = load_builtin_raw_manifests()
    user_engines = load_user_raw_manifests(state.workspace.engines_dir)
    user_engines[engine_id] = (parsed, str(target_file))

    try:
        resolved, _ = resolve_engine_manifests(builtin_engines, user_engines)
        validated = EngineManifest.model_validate(resolved[engine_id].model_dump(mode="python"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    expr_errors = validate_manifest_expressions(validated)
    if expr_errors:
        raise HTTPException(status_code=400, detail="; ".join(expr_errors))

    existed = target_file.exists()
    prev_text = target_file.read_text(encoding="utf-8") if existed else None
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(yaml.safe_dump(parsed, sort_keys=False), encoding="utf-8")

    try:
        state.registry.reload()
        if hasattr(state.artifact_registry, "refresh_detectors"):
            state.artifact_registry.refresh_detectors(state.registry)
    except ManifestLoadError as exc:
        if existed and prev_text is not None:
            target_file.write_text(prev_text, encoding="utf-8")
        else:
            target_file.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "id": engine_id,
        "path": str(target_file.resolve()),
        "created": not existed,
        "engine": serialize_engine_summary(state, engine_id),
    }


@router.delete("/custom/{engine_id:path}")
async def delete_custom_engine(engine_id: str, request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "delete custom engine manifests")
    state = request.app.state.chassis
    _, _, target_file = _resolve_custom_manifest_path(state, engine_id)
    if not target_file.is_file():
        raise HTTPException(status_code=404, detail=f"Custom engine manifest {engine_id!r} not found")

    prev_text = target_file.read_text(encoding="utf-8")
    target_file.unlink()
    try:
        state.registry.reload()
        if hasattr(state.artifact_registry, "refresh_detectors"):
            state.artifact_registry.refresh_detectors(state.registry)
    except ManifestLoadError as exc:
        target_file.write_text(prev_text, encoding="utf-8")
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete {engine_id!r}: {exc}",
        ) from exc

    return {"deleted": True, "id": engine_id}


@router.post("/{engine_id:path}/doctor")
async def engine_doctor(engine_id: str, request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "run engine doctor")
    state = request.app.state.chassis
    return await run_component_doctor(state, engine_id)


@router.post("/{engine_id:path}/install", status_code=202)
async def install_engine(engine_id: str, body: EngineInstallRequest, request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "install or provision engines")
    state = request.app.state.chassis
    jobs = _get_install_jobs(state)
    tasks = _get_install_tasks(state)

    job_id = uuid.uuid4().hex[:12]
    now = utc_now_iso()
    job: dict[str, Any] = {
        "job_id": job_id,
        "engine_id": engine_id,
        "status": "queued",
        "stage": "queued",
        "logs": [],
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    jobs[job_id] = job

    async def _run_install_job() -> None:
        job["status"] = "running"
        job["stage"] = "starting"
        job["updated_at"] = utc_now_iso()
        provisioner = EngineProvisioner(
            state.workspace,
            state.config_store,
            registry=state.registry,
            proxy_url=state.hf_client.proxy_url,
        )

        def _on_stage(stage: str) -> None:
            job["stage"] = stage
            job["updated_at"] = utc_now_iso()

        def _on_log(line: str) -> None:
            job["logs"].append(line)
            if len(job["logs"]) > 200:
                del job["logs"][:-200]
            job["updated_at"] = utc_now_iso()

        extra_egress_hosts: list[str] = []
        try:
            manifest = (
                state.registry.get_component(engine_id)
                if ":" not in engine_id
                else state.registry.get_manifest(engine_id)
            )
            for strat in manifest.provisioning.strategies:
                extra_egress_hosts.extend(strat.egress_hosts)
        except Exception:
            pass

        try:
            with state.egress_watchdog.temporary_allowlist(extra_egress_hosts):
                res = await provisioner.provision_component(
                    engine_id,
                    state.hardware,
                    existing_binary=body.existing_binary,
                    on_stage=_on_stage,
                    on_log=_on_log,
                )
            job["result"] = asdict(res)
            job["status"] = res.status
            job["stage"] = res.detail
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["stage"] = f"failed: {exc}"
        finally:
            job["updated_at"] = utc_now_iso()
            tasks.pop(job_id, None)

    task = asyncio.create_task(_run_install_job(), name=f"chassis-engine-install-{job_id}")
    tasks[job_id] = task
    state.background_tasks.add(task)
    task.add_done_callback(state.background_tasks.discard)
    return {
        "job_id": job_id,
        "engine_id": engine_id,
        "status": job["status"],
        "created_at": job["created_at"],
    }


@router.post("/{engine_id:path}/fork", status_code=201)
async def fork_engine(engine_id: str, body: EngineForkRequest, request: Request) -> dict[str, Any]:
    _reject_plugin_token(request, "fork engine manifests")
    state = request.app.state.chassis
    if not _VARIANT_RE.match(body.new_variant):
        raise HTTPException(status_code=400, detail=f"Invalid variant name: {body.new_variant!r}")
    try:
        parent = state.registry.get_manifest(engine_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    new_id = f"{parent.family}:{body.new_variant}"
    if new_id in {m.id for m in state.registry.list_manifests()}:
        raise HTTPException(status_code=409, detail=f"Engine {new_id!r} already exists")

    doc: dict[str, Any] = {
        "schema_version": 1,
        "id": new_id,
        "extends": parent.id,
        "tier": "user",
        "default_on_match": False,
        "display_name": body.display_name or f"{parent.display_name} ({body.new_variant})",
        "description": body.description or f"Custom fork of {parent.id}",
    }
    if body.priority is not None:
        doc["priority"] = int(body.priority)
    if body.repo:
        doc["provisioning"] = {"repo": body.repo}

    target_dir = state.workspace.engines_dir / parent.family
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / f"{body.new_variant}.yaml"
    target_file.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    try:
        state.registry.reload()
        if hasattr(state.artifact_registry, "refresh_detectors"):
            state.artifact_registry.refresh_detectors(state.registry)
    except ManifestLoadError as exc:
        target_file.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "id": new_id,
        "path": str(target_file.resolve()),
        "engine": serialize_engine_summary(state, new_id),
    }


@router.get("/{engine_id:path}")
async def get_engine(engine_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        manifest = state.registry.get_manifest(engine_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "summary": serialize_engine_summary(state, manifest.id),
        "manifest": manifest.model_dump(mode="json"),
        "sources": state.registry.get_sources(manifest.id),
    }
