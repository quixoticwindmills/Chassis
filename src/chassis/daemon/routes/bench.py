"""Benchmark runs, memory simulator, Performance Matrix export/import, and Power Control routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from chassis.bench.estimator import estimate_memory_footprint, total_target_vram_mib
from chassis.bench.matrix import (
    export_matrix_csv,
    export_matrix_jsonl,
    export_matrix_markdown,
    export_matrix_tsv,
    export_row_as_recipe,
    import_external_matrix,
    normalize_matrix_row_for_ui,
    query_local_matrix_rows,
)
from chassis.core.models import KvQuant, OffloadStrategy
from chassis.daemon.security import require_admin, require_scope_dep
from chassis.hardware.power import PowerControlError
from chassis.worker.supervisor import resolve_config_launch_assets

router = APIRouter(prefix="/api/v1", tags=["bench"])


class StartBenchRunRequest(BaseModel):
    config_id: str
    mode: str = "target_ctx"  # target_ctx | speed_floor | probe
    profile_name: str = "quick"
    power_limits_w: list[int] | None = None
    speed_floor_tps: float | None = None


class MatrixImportRequest(BaseModel):
    content: str
    format: str = "csv"  # csv | tsv | jsonl


class MemorySimulateRequest(BaseModel):
    artifact_id: str
    gpu_pools: list[str]
    n_ctx: int = 8192
    parallel: int = 1
    kv_quant_k: str = "q8_0"
    kv_quant_v: str = "q8_0"
    offload_strategy: OffloadStrategy = "vram_only"
    moe_ram_mib: int | None = None
    engine_component: str | None = None


class PowerApplyRequest(BaseModel):
    limits_w: dict[str, int]


async def schedule_benchmark_run(
    state: Any,
    *,
    config: Any,
    artifact: Any,
    mode: str,
    profile_name: str,
    power_limits_w: list[int] | None = None,
    speed_floor_tps: float | None = None,
    task_prefix: str = "chassis-bench",
    require_binary: bool = True,
) -> str:
    """Validate engine binary (when required), create DB run row, and launch background execution."""
    lock = state.config_store.load_upstream_lock()
    comp_lock = lock.components.get(config.engine_component)
    engine_ver = comp_lock.active_version if comp_lock and comp_lock.active_version else "local"

    binary_path = None
    adapter = None
    try:
        binary_path = state.workspace.resolve_component_binary(lock, config.engine_component)
        adapter = state.registry.get(config.engine_component)
    except Exception as exc:
        if require_binary:
            raise HTTPException(
                status_code=409,
                detail=f"Engine binary for {config.engine_component!r} is not installed or invalid: {exc}",
            ) from exc

    template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
        config,
        artifact,
        config_store=state.config_store,
        template_registry=state.template_registry,
        lora_registry=state.lora_registry,
    )
    eff_artifact = artifact
    if mmproj_path is not None and not eff_artifact.mmproj_path:
        eff_artifact = eff_artifact.model_copy(update={"mmproj_path": str(mmproj_path)})

    run_id = await state.benchmark_runner.create_sweep_run(
        config=config,
        artifact=eff_artifact,
        engine_version=engine_ver,
        mode=mode,
        profile_name=profile_name,
        power_limits_w=power_limits_w,
        adapter=adapter,
        speed_floor_tps=speed_floor_tps,
    )

    if binary_path is not None and adapter is not None:
        task = asyncio.create_task(
            state.benchmark_runner.execute_run(
                run_id=run_id,
                config=config,
                artifact=eff_artifact,
                adapter=adapter,
                binary_path=binary_path,
                hw=state.hardware,
                template_path=template_path,
                lora_paths=lora_paths,
            ),
            name=f"{task_prefix}-{run_id}",
        )
        state.background_tasks.add(task)
        task.add_done_callback(state.background_tasks.discard)

    return run_id


@router.post("/benchmarks/runs", status_code=202, dependencies=[Depends(require_admin)])
async def create_benchmark_run(body: StartBenchRunRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    config = state.config_store.load_config(body.config_id)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Config {body.config_id!r} not found")
    artifact = state.artifact_registry.get_artifact(config.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {config.artifact_id!r} not found")

    run_id = await schedule_benchmark_run(
        state,
        config=config,
        artifact=artifact,
        mode=body.mode,
        profile_name=body.profile_name,
        power_limits_w=body.power_limits_w,
        speed_floor_tps=body.speed_floor_tps,
        require_binary=True,
    )
    return {"run_id": run_id, "status": "queued"}


@router.get("/benchmarks/runs", dependencies=[Depends(require_admin)])
async def list_benchmark_runs(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    state = request.app.state.chassis
    return await state.benchmark_repo.list_runs(limit=limit)


@router.get("/benchmarks/runs/{run_id}", dependencies=[Depends(require_admin)])
async def get_benchmark_run(run_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    run = await state.benchmark_repo.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Benchmark run {run_id!r} not found")
    trials = await state.benchmark_repo.list_trials(run_id)
    return {"run": run, "trials": trials}


@router.post("/benchmarks/runs/{run_id}/cancel", dependencies=[Depends(require_admin)])
async def cancel_benchmark_run(run_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    cancelled = state.benchmark_runner.cancel_run(run_id)
    return {"run_id": run_id, "cancel_requested": cancelled}


@router.post("/memory/simulate", dependencies=[Depends(require_admin)])
async def simulate_memory_budget(body: MemorySimulateRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    artifact = state.artifact_registry.get_artifact(body.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {body.artifact_id!r} not found")

    computed_vram = total_target_vram_mib(state.hardware, body.gpu_pools)
    target_vram = computed_vram if (computed_vram > 0 or not body.gpu_pools) else 24576
    target_ram = state.hardware.host_memory.ram_usable_mib
    est = estimate_memory_footprint(
        artifact=artifact,
        n_ctx=body.n_ctx,
        parallel=body.parallel,
        kv_quant=KvQuant(k=body.kv_quant_k, v=body.kv_quant_v),
        offload_strategy=body.offload_strategy,
        target_vram_mib=target_vram,
        target_ram_mib=target_ram,
        moe_ram_mib=body.moe_ram_mib,
        engine_component=body.engine_component,
        registry=state.registry,
    )
    return {
        "weights_mib": est.weights_mib,
        "kv_cache_mib": est.kv_cache_mib,
        "compute_overhead_mib": est.compute_overhead_mib,
        "estimated_vram_mib": est.estimated_vram_mib,
        "estimated_ram_mib": est.estimated_ram_mib,
        "target_vram_mib": target_vram,
        "target_ram_mib": target_ram,
        "fits_vram": est.fits_vram,
        "fits_ram": est.fits_ram,
    }


@router.get("/matrix", response_model=None, dependencies=[Depends(require_admin)])
async def get_matrix(request: Request, format: str = "json", limit: int = 500) -> Any:
    state = request.app.state.chassis
    artifacts = state.artifact_registry.list_artifacts()
    art_map: dict[str, tuple[str, str]] = {}
    for a in artifacts:
        entry = (a.name, a.quant or "unknown")
        if a.content_sha256:
            art_map[a.content_sha256] = entry
        if a.sha256:
            art_map[a.sha256] = entry
        art_map[a.artifact_id] = entry
    rows = await query_local_matrix_rows(
        state.db, state.hardware, artifact_names_by_sha=art_map, limit=limit
    )

    fmt = format.lower().strip()
    if fmt == "csv":
        return PlainTextResponse(export_matrix_csv(rows), media_type="text/csv")
    if fmt == "tsv":
        return PlainTextResponse(export_matrix_tsv(rows), media_type="text/tab-separated-values")
    if fmt == "jsonl":
        return PlainTextResponse(export_matrix_jsonl(rows), media_type="application/x-ndjson")
    if fmt == "markdown":
        return PlainTextResponse(export_matrix_markdown(rows), media_type="text/markdown")
    ui_rows = [normalize_matrix_row_for_ui(r, source="local") for r in rows]
    return {"rows": ui_rows, "count": len(ui_rows)}


@router.post("/matrix/import", dependencies=[Depends(require_admin)])
async def import_matrix_sheet(body: MatrixImportRequest) -> dict[str, Any]:
    try:
        rows = import_external_matrix(body.content, fmt=body.format)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse matrix sheet: {exc}") from exc
    ui_rows = [normalize_matrix_row_for_ui(r, source="community") for r in rows]
    return {"rows": ui_rows, "count": len(ui_rows)}


@router.post("/matrix/recipe", dependencies=[Depends(require_admin)])
async def build_recipe_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return export_row_as_recipe(row)


@router.post("/power/apply", dependencies=[Depends(require_scope_dep("power:write"))])
async def apply_power_limits(body: PowerApplyRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    if not state.power_controller.enabled:
        raise HTTPException(
            status_code=403,
            detail="Power limiting is disabled (zero-sudo default). Enable opt-in Linux helper first.",
        )
    settings = state.config_store.load_settings()
    try:
        results = await state.power_controller.apply_power_limits(
            state.hardware,
            body.limits_w,
            psu_cap_w=settings.power_psu_cap_w,
            record_recovery=False,
        )
        applied = {pci: res.applied_w for pci, res in results.items()}
    except PowerControlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await state.audit_repo.record(
        category="power",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="power_limits_applied",
        details={"applied_w": applied},
    )
    return {"applied_w": applied}
