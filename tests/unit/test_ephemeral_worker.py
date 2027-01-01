"""Regression tests for shared ephemeral_worker / router_exclusive_pause primitives."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chassis.bench.runner import BenchmarkRunner
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    HardwareProfile,
    ModelArtifact,
    RunConfig,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.engines.registry import build_registry
from chassis.hardware.probe import probe_hardware
from chassis.worker.ephemeral import (
    find_free_loopback_port,
    router_exclusive_pause,
    wait_for_http_ready,
)
from chassis.worker.supervisor import WorkerRunResult
from tests.fakes.fake_nvml import make_single_3090_nvml


@pytest.mark.asyncio
async def test_wait_for_http_ready_aborts_when_worker_task_crashes() -> None:
    async def _crash() -> None:
        await asyncio.sleep(0.1)
        raise RuntimeError("boom")

    task = asyncio.create_task(_crash())
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="boom"):
        await wait_for_http_ready(
            f"http://127.0.0.1:{find_free_loopback_port()}/health",
            timeout_s=30.0,
            worker_task=task,
        )
    assert time.monotonic() - start < 1.0


@pytest.mark.asyncio
async def test_wait_for_http_ready_aborts_on_nonzero_exit() -> None:
    async def _exit() -> WorkerRunResult:
        await asyncio.sleep(0.05)
        return WorkerRunResult(exit_code=125, containment_mode="x")

    task = asyncio.create_task(_exit())
    start = time.monotonic()
    assert await wait_for_http_ready(
        f"http://127.0.0.1:{find_free_loopback_port()}/health",
        timeout_s=30.0,
        worker_task=task,
        raise_on_timeout=False,
    ) is False
    assert time.monotonic() - start < 1.0


class _FakeRouter:
    def __init__(self, order: list[str], *, fail_pause: bool = False) -> None:
        self.order = order
        self.fail_pause = fail_pause

    async def pause_config(self, cid: str) -> None:
        self.order.append(f"pause_config:{cid}")
        if self.fail_pause:
            raise RuntimeError("pause failed")

    async def pause_all(self) -> None:
        self.order.append("pause_all")

    async def unload_config(self, cid: str) -> None:
        self.order.append(f"unload_config:{cid}")

    async def unload_all(self) -> None:
        self.order.append("unload_all")

    async def resume_config(self, cid: str) -> None:
        self.order.append(f"resume_config:{cid}")

    async def resume_all(self) -> None:
        self.order.append("resume_all")


class _FakeLease:
    def __init__(self, order: list[str]) -> None:
        self.order = order

    async def acquire(self, **kwargs: Any) -> dict[str, Any]:
        self.order.append("acquire")
        return {"lease_id": "lease-1"}

    async def release(self, lease_id: str, *, reason: str = "") -> bool:
        self.order.append(f"release:{lease_id}")
        return True


class _FakeRecovery:
    def __init__(self) -> None:
        self.paused_configs: list[str] = []

    def record_paused_configs(self, configs: list[str]) -> None:
        self.paused_configs = list(configs)

    def clear_paused_configs(self, configs: list[str] | None = None) -> None:
        self.paused_configs = []


@pytest.mark.asyncio
async def test_router_exclusive_pause_resumes_before_lease_release() -> None:
    order: list[str] = []
    async with router_exclusive_pause(
        _FakeRouter(order), _FakeLease(order), _FakeRecovery(),
        target_config_id="cfg-1", owner="test",
    ):
        assert order[0] == "acquire"
    assert order.index("resume_config:cfg-1") < order.index("release:lease-1")


@pytest.mark.asyncio
async def test_router_exclusive_pause_pause_all_resumes_before_release() -> None:
    order: list[str] = []
    async with router_exclusive_pause(
        _FakeRouter(order), None, _FakeRecovery(), pause_all=True, owner="test",
    ):
        pass
    assert order == ["pause_all", "unload_all", "resume_all"]


@pytest.mark.asyncio
async def test_router_exclusive_pause_failed_pause_does_not_leak_journal() -> None:
    order: list[str] = []
    recovery = _FakeRecovery()
    with pytest.raises(RuntimeError, match="pause failed"):
        async with router_exclusive_pause(
            _FakeRouter(order, fail_pause=True), _FakeLease(order), recovery,
            target_config_id="cfg-1", owner="test",
        ):
            pass
    assert recovery.paused_configs == []
    assert "resume_config:cfg-1" not in order
    assert "release:lease-1" in order


@pytest.mark.asyncio
async def test_sweep_cancelled_error_marks_trial_and_run_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    nvml = make_single_3090_nvml()
    hw: HardwareProfile = probe_hardware(nvml_backend=nvml)
    gpu = hw.gpus[0]
    config = RunConfig(
        config_id="cfg-1", status="ready", expose_in_api=False, artifact_id="sha256:x",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[ConfigGpuBinding(pool=gpu.pool, pci_bus_id=gpu.pci_bus_id, gpu_uuid=gpu.gpu_uuid)]),
        runtime=ConfigRuntime(),
    )
    artifact = ModelArtifact(artifact_id="sha256:x", name="m.gguf", path="/tmp/m.gguf", format="gguf", size_bytes=1, sha256="x")
    adapter = build_registry().get("llama.cpp:baseline")

    @asynccontextmanager
    async def _fake_session(**kwargs: Any) -> Any:
        task: asyncio.Task[Any] = asyncio.create_task(asyncio.sleep(0))
        yield SimpleNamespace(port=1, worker_task=task, stop_event=asyncio.Event(), pid_box=[])

    async def _cancel(*args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError()

    monkeypatch.setattr("chassis.bench.runner.ephemeral_worker_session", _fake_session)
    monkeypatch.setattr("chassis.bench.runner.measure_sse_completion", _cancel)
    monkeypatch.setattr("chassis.bench.runner._measure_process_rss_mib", lambda pid: 0)
    monkeypatch.setattr("chassis.bench.runner._snapshot_gpu_metrics", lambda *a, **k: {})

    async with Database(ws.db_path) as db:
        await db.migrate()
        repo = BenchmarkRepository(db)
        await repo.create_run(run_id="run-1", mode="target_ctx", profile_name="quick",
                              artifact_sha256="x", config={"profile": {"passes": 1, "gen_tokens": 8}},
                              config_id="cfg-1", status="queued")
        await repo.create_trial(trial_id="run-1-t001", run_id="run-1", seq=1,
                                engine_component="llama.cpp:baseline", engine_version="local",
                                offload_strategy="auto", quality_shortcuts=[], n_ctx=1024, parallel=1,
                                prompt_fill_tokens=256, kv_quant_k="q8_0", kv_quant_v="q8_0",
                                concurrency=1, status="pending")
        runner = BenchmarkRunner(workspace=ws, db=db, config_store=ConfigStore(ws),
                                 recovery=RecoveryJournalManager(ws), nvml_backend=nvml)
        with pytest.raises(asyncio.CancelledError):
            await runner.execute_run(run_id="run-1", config=config, artifact=artifact,
                                     adapter=adapter, binary_path=Path("/bin/true"), hw=hw, pause_router=False)
        assert (await repo.get_run("run-1"))["status"] == "cancelled"
        trials = await repo.list_trials("run-1")
        assert trials[0]["status"] == "cancelled"
