"""Shared ephemeral-worker lifecycle and router-pause isolation primitives."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from chassis.worker.supervisor import WorkerSpecFile, run_supervised_worker, spawn_ephemeral_worker


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _task_failure(task: asyncio.Task[Any]) -> str | None:
    if task.cancelled():
        return "worker task was cancelled"
    exc = task.exception()
    if exc is not None:
        return f"worker task raised {exc!r}"
    try:
        result = task.result()
    except Exception as exc:  # pragma: no cover - defensive
        return f"worker task raised {exc!r}"
    if isinstance(result, int) and result != 0:
        return f"worker exited with code {result}"
    code = getattr(result, "exit_code", None)
    if isinstance(code, int) and code != 0:
        return f"worker exited with code {code}"
    return None


async def wait_for_http_ready(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    worker_task: asyncio.Task[Any] | None = None,
    raise_on_timeout: bool = True,
    expected_status: int | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s

    def _check_task() -> bool:
        if worker_task is not None and worker_task.done():
            failure = _task_failure(worker_task) or "worker exited before becoming ready"
            if raise_on_timeout:
                raise RuntimeError(f"Ephemeral worker exited before {url} became ready: {failure}")
            return True  # signal: done, not ready
        return False

    async with httpx.AsyncClient(headers=headers or {}, timeout=1.5) as client:
        while time.monotonic() < deadline:
            if _check_task():
                return False
            try:
                resp = await client.get(url)
                if expected_status is not None:
                    if resp.status_code == expected_status:
                        return True
                elif resp.status_code < 500:
                    return True
            except Exception:
                pass
            if _check_task():
                return False
            await asyncio.sleep(0.05)
    if raise_on_timeout:
        raise TimeoutError(f"Ephemeral worker at {url} did not become ready in {timeout_s}s")
    return False


@asynccontextmanager
async def router_exclusive_pause(
    router_client: Any | None = None,
    lease_manager: Any | None = None,
    recovery: Any | None = None,
    *,
    target_config_id: str | None = None,
    owner: str = "chassis:bench",
    pause_all: bool = False,
    gpu_uuids: list[str] | None = None,
    ttl_s: float = 600.0,
    restrict_router_auth: bool = False,
    suppress_pause_errors: bool = False,
    release_reason: str = "exclusive_pause_complete",
) -> AsyncIterator[str | None]:
    _ = gpu_uuids  # accepted for call-site symmetry; lease acquisition keys off config pools
    lease_id: str | None = None
    paused_kind: str | None = None  # "config" | "all"
    paused_ids: list[str] = []

    if lease_manager is not None and target_config_id is not None:
        lease = await lease_manager.acquire(
            mode="router_exclusive",
            owner=owner,
            target_config_id=target_config_id,
            ttl_seconds=int(ttl_s),
            restrict_router_auth=restrict_router_auth,
        )
        if isinstance(lease, dict) and lease.get("lease_id"):
            lease_id = str(lease["lease_id"])

    try:
        if router_client is not None:
            if pause_all:
                try:
                    await router_client.pause_all()
                    paused_kind, paused_ids = "all", ["*"]
                except Exception:
                    if not suppress_pause_errors:
                        raise
                if paused_kind == "all":
                    with contextlib.suppress(Exception):
                        await router_client.unload_all()
            elif target_config_id is not None:
                try:
                    await router_client.pause_config(target_config_id)
                    paused_kind, paused_ids = "config", [target_config_id]
                except Exception:
                    if not suppress_pause_errors:
                        raise
                if paused_kind == "config":
                    with contextlib.suppress(Exception):
                        await router_client.unload_config(target_config_id)
            if paused_kind is not None and recovery is not None:
                # Only record after pause succeeded.
                with contextlib.suppress(Exception):
                    recovery.record_paused_configs(paused_ids)
        yield lease_id
    finally:
        # Resume + clear journal BEFORE releasing the lease.
        if paused_kind == "config" and router_client is not None and target_config_id is not None:
            with contextlib.suppress(Exception):
                await router_client.resume_config(target_config_id)
            if recovery is not None:
                with contextlib.suppress(Exception):
                    recovery.clear_paused_configs(paused_ids)
        elif paused_kind == "all" and router_client is not None:
            with contextlib.suppress(Exception):
                await router_client.resume_all()
            if recovery is not None:
                with contextlib.suppress(Exception):
                    recovery.clear_paused_configs(paused_ids)
        if lease_id is not None and lease_manager is not None:
            with contextlib.suppress(Exception):
                await lease_manager.release(lease_id, reason=release_reason)


@dataclass
class EphemeralWorkerHandle:
    port: int
    base_url: str
    worker_id: str
    worker_task: asyncio.Task[Any]
    spec: WorkerSpecFile | None = None
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    ready: bool = False
    pid_box: list[int] = field(default_factory=list)

    @property
    def pid(self) -> int | None:
        return self.pid_box[0] if self.pid_box else None


def _record(recovery: Any, worker_id: str, port: int, gpu_uuids: list[str], pid: int = 0) -> None:
    if recovery is None:
        return
    with contextlib.suppress(Exception):
        recovery.record_ephemeral_worker(worker_id, pid=int(pid), port=int(port), gpu_uuids=list(gpu_uuids))


def _clear(recovery: Any, worker_id: str) -> None:
    if recovery is None:
        return
    with contextlib.suppress(Exception):
        recovery.clear_ephemeral_worker(worker_id)


@asynccontextmanager
async def ephemeral_worker_session(
    *,
    workspace: Any,
    config: Any,
    artifact: Any,
    binary_path: Path | str,
    adapter: Any | None = None,
    hw: Any | None = None,
    port: int | None = None,
    use_subprocess: bool | None = None,
    nvml_backend: Any | None = None,
    template_path: Path | str | None = None,
    lora_paths: dict[int, Path | str] | None = None,
    prefer_systemd: bool = False,
    log_path: Path | None = None,
    recovery: Any | None = None,
    worker_id: str | None = None,
    gpu_uuids: list[str] | None = None,
    check_endpoint: str = "/health",
    timeout_s: float = 30.0,
    headers: dict[str, str] | None = None,
    raise_on_timeout: bool = True,
    on_started: Any | None = None,
    expected_status: int | None = None,
) -> AsyncIterator[EphemeralWorkerHandle]:
    port = int(port if port is not None else find_free_loopback_port())
    worker_id = worker_id or f"ephemeral-{uuid.uuid4().hex[:12]}"
    gpu_uuids = list(gpu_uuids or [])
    stop_event = asyncio.Event()
    pid_box: list[int] = []
    if use_subprocess is None:
        use_subprocess = nvml_backend is None or adapter is None or hw is None
    spec: WorkerSpecFile | None = None
    if use_subprocess:
        spec = WorkerSpecFile(
            config=config,
            artifact=artifact,
            binary_path=str(binary_path),
            template_path=str(template_path) if template_path else None,
            lora_paths={str(k): str(v) for k, v in (lora_paths or {}).items()},
            prefer_systemd=prefer_systemd,
        )

    def _capture(handle: Any) -> None:
        if getattr(handle, "pid", None):
            pid_box.append(handle.pid)
            _record(recovery, worker_id, port, gpu_uuids, pid=handle.pid)

    _record(recovery, worker_id, port, gpu_uuids)

    if use_subprocess:
        assert spec is not None

        async def _run_subproc() -> int:
            async with spawn_ephemeral_worker(
                spec, port=port, chassis_home=workspace.root, log_path=log_path
            ) as proc:
                if proc.pid:
                    pid_box.append(proc.pid)
                    _record(recovery, worker_id, port, gpu_uuids, pid=proc.pid)
                stop_wait = asyncio.create_task(stop_event.wait())
                proc_wait = asyncio.create_task(proc.wait())
                try:
                    await asyncio.wait({stop_wait, proc_wait}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    stop_wait.cancel()
                    proc_wait.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await stop_wait
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await proc_wait
                if proc_wait.done() and not proc_wait.cancelled():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        return int(proc_wait.result())
                return int(proc.returncode) if proc.returncode is not None else 0

        worker_task: asyncio.Task[Any] = asyncio.create_task(_run_subproc())
    else:
        worker_task = asyncio.create_task(
            run_supervised_worker(
                workspace=workspace,
                config=config,
                artifact=artifact,
                adapter=adapter,
                binary_path=Path(binary_path),
                port=port,
                hw=hw,
                template_path=Path(template_path) if template_path else None,
                lora_paths={int(k): Path(v) for k, v in (lora_paths or {}).items()} or None,
                prefer_systemd=prefer_systemd,
                nvml_backend=nvml_backend,
                external_stop_event=stop_event,
                on_started=on_started or _capture,
            )
        )
    handle = EphemeralWorkerHandle(
        port=port,
        base_url=f"http://127.0.0.1:{port}",
        worker_id=worker_id,
        worker_task=worker_task,
        spec=spec,
        stop_event=stop_event,
        pid_box=pid_box,
    )
    try:
        handle.ready = await wait_for_http_ready(
            f"{handle.base_url}{check_endpoint}",
            headers=headers,
            timeout_s=timeout_s,
            worker_task=worker_task,
            raise_on_timeout=raise_on_timeout,
            expected_status=expected_status,
        )
        yield handle
    finally:
        try:
            stop_event.set()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(worker_task, timeout=20.0)
            if not worker_task.done():
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await worker_task
            elif not worker_task.cancelled():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    worker_task.exception()
        finally:
            _clear(recovery, worker_id)
