"""Shared daemon service layer: operations formerly cross-imported between routes."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _repo_meta(repo: str | None) -> dict[str, str]:
    if not repo:
        return {}
    return {
        "repo": repo,
        "github_url": f"https://github.com/{repo}",
        "releases_url": f"https://github.com/{repo}/releases",
    }


async def apply_config_power(state: Any, config_id: str) -> None:
    try:
        config = state.config_store.load_config(config_id)
    except Exception:
        return
    if config is None:
        return
    try:
        settings = state.config_store.load_settings()
    except Exception:
        return
    if not settings.power_enabled or not state.power_controller.enabled:
        return
    try:
        limits: dict[str, int] | None = None
        if config.power_limits_w:
            limits = dict(config.power_limits_w)
        elif config.power_profile:
            profile = next(
                (p for p in settings.power_profiles if p.id == config.power_profile), None
            )
            if profile is not None and profile.limits_w:
                limits = dict(profile.limits_w)
        if limits:
            await state.power_controller.apply_power_limits(
                state.hardware,
                limits,
                psu_cap_w=settings.power_psu_cap_w,
                record_recovery=False,
            )
    except Exception:
        logger.warning("Failed to apply power limits for config %s", config_id, exc_info=True)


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
    from fastapi import HTTPException

    from chassis.worker.supervisor import resolve_config_launch_assets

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


async def run_component_doctor(state: Any, component: str) -> dict[str, Any]:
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


_FINISHED = {"failed", "complete", "completed", "success", "succeeded", "cancelled", "canceled", "ready", "installed", "done", "warn", "skipped"}


class EngineInstallJobRegistry:
    """Bounded registry of engine-install jobs/tasks (max 50 finished jobs retained)."""

    def __init__(self, max_completed: int = 50) -> None:
        self.max_completed = max_completed
        self._jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    @property
    def jobs(self) -> dict[str, dict[str, Any]]:
        return self._jobs

    @property
    def tasks(self) -> dict[str, asyncio.Task[None]]:
        return self._tasks

    def put(self, job: dict[str, Any]) -> dict[str, Any]:
        self._jobs[str(job["job_id"])] = job
        self.prune_finished()
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        return sorted(self._jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)

    def register_task(self, job_id: str, task: asyncio.Task[None]) -> None:
        self._tasks[job_id] = task

    def pop_task(self, job_id: str) -> asyncio.Task[None] | None:
        task = self._tasks.pop(job_id, None)
        self.prune_finished()
        return task

    def prune_finished(self) -> None:
        finished = [
            j for j in self._jobs.values()
            if str(j.get("status", "")).lower() in _FINISHED
        ]
        excess = len(finished) - self.max_completed
        if excess <= 0:
            return
        finished.sort(key=lambda j: j.get("created_at", ""))
        for job in finished[:excess]:
            self._jobs.pop(str(job["job_id"]), None)
