"""Integration tests for pause-isolated benchmarks, SQLite checkpoint/resume, and mid-sweep crash recovery."""

from __future__ import annotations

import asyncio
import shutil
import socket
import stat
import sys
import time
from pathlib import Path

import httpx
import pytest

from chassis.bench.matrix import query_local_matrix_rows
from chassis.bench.runner import BenchmarkRunner
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    HardwareProfile,
    KvQuant,
    RolesConfig,
    SettingsConfig,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.engines.registry import build_registry
from chassis.hardware.power import PowerApplyResult, validate_power_targets
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import inspect_gguf_artifact
from chassis.router.client import RouterClient
from chassis.router.compiler import compile_llama_swap_config
from chassis.router.lifecycle import RouterLifecycleManager
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

FAKE_ENGINE_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_engine_server.py"
FAKE_SWAP_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_llama_swap.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_wrapper(tmp_path: Path, name: str, script_path: Path) -> Path:
    d = tmp_path / f"bin_{name}"
    d.mkdir(parents=True, exist_ok=True)
    copied = d / script_path.name
    shutil.copy2(script_path, copied)
    wrapper = d / name
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"sys.argv[0] = {str(copied)!r}\n"
        f"runpy.run_path({str(copied)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


class _FakePowerController:
    enabled: bool = True

    def __init__(self) -> None:
        self.applied_history: list[tuple[str, int]] = []

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]:
        return validate_power_targets(hw, targets_w, psu_cap_w=psu_cap_w)

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> PowerApplyResult:
        _ = (current_limits_w, record_recovery)
        self.validate_and_clamp(hw, {pci_bus_id: watts}, psu_cap_w=psu_cap_w)
        self.applied_history.append((pci_bus_id, watts))
        return PowerApplyResult(pci_bus_id=pci_bus_id, requested_w=watts, applied_w=watts)


async def _wait_router(port: int) -> None:
    deadline = time.monotonic() + 6.0
    async with httpx.AsyncClient(timeout=1.0) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"http://127.0.0.1:{port}/v1/models")).status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError("FakeLlamaSwap never came up")


@pytest.mark.asyncio
async def test_pause_isolated_benchmark_checkpoint_resume_and_crash_replay(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    router_port = _free_port()
    store.save_settings(SettingsConfig(router_port=router_port))

    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)

    gguf = write_synthetic_gguf(tmp_path / "model.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)

    config = RunConfig(
        config_id="bench-config",
        status="ready",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=hw.gpus[0].pci_bus_id,
                    gpu_uuid=hw.gpus[0].gpu_uuid,
                )
            ],
            calibrated_capacities_mib={"gpu0": 16000},
        ),
        runtime=ConfigRuntime(n_ctx=4096, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
    )
    store.save_config(config)

    fake_engine_bin = _make_wrapper(tmp_path, "llama-server", FAKE_ENGINE_SCRIPT)
    fake_swap_bin = _make_wrapper(tmp_path, "llama-swap", FAKE_SWAP_SCRIPT)

    compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=[config], roles=RolesConfig())
    ws.llama_swap_yaml.write_text(compiled.yaml_text, encoding="utf-8")

    lifecycle = RouterLifecycleManager(ws, store.load_settings())
    lifecycle.ensure_running(fake_swap_bin, ws.llama_swap_yaml)

    try:
        await _wait_router(router_port)
        router_client = RouterClient(base_url=f"http://127.0.0.1:{router_port}")
        recovery = RecoveryJournalManager(ws)
        power_ctrl = _FakePowerController()

        async with Database(ws.db_path) as db:
            await db.migrate()
            runner = BenchmarkRunner(
                workspace=ws,
                db=db,
                config_store=store,
                recovery=recovery,
                router_client=router_client,
                power_controller=power_ctrl,
                nvml_backend=nvml,
            )

            # 1. Create a quick sweep with a power cap -> 2 trials (fill 0.10 & 0.50)
            run_id = await runner.create_sweep_run(
                config=config,
                artifact=artifact,
                engine_version="b5000",
                mode="target_ctx",
                profile_name="quick",
                power_limits_w=[250],
            )
            bench_repo = BenchmarkRepository(db)
            trials = await bench_repo.list_trials(run_id)
            assert len(trials) == 2

            # 2. Simulate checkpoint/resume: mark trial 1 as already passed before running!
            await bench_repo.update_trial(
                trials[0]["trial_id"],
                status="passed",
                client_ttft_ms=111.0,
                client_effective_prefill_tps=999.0,
                client_decode_tps=88.0,
                sanity_passed=1,
            )

            summary = await runner.execute_run(
                run_id=run_id,
                config=config,
                artifact=artifact,
                adapter=build_registry().get("llama.cpp:baseline"),
                binary_path=fake_engine_bin,
                hw=hw,
                prefer_systemd=False,
                pause_router=True,
            )
            assert summary["status"] == "completed"
            assert summary["completed_trials"] == 2

            # Trial 1 kept its checkpointed value (was NOT re-run), trial 2 ran and passed sanity!
            after_trials = await bench_repo.list_trials(run_id)
            assert after_trials[0]["client_decode_tps"] == pytest.approx(88.0)
            assert after_trials[1]["status"] == "passed"
            assert after_trials[1]["sanity_passed"] == 1
            assert after_trials[1]["client_decode_tps"] > 0

            # Power cap 250W was applied AND live pre-sweep baseline (300W) restored in `finally`!
            assert power_ctrl.applied_history[0] == (hw.gpus[0].pci_bus_id, 250)
            assert power_ctrl.applied_history[-1] == (hw.gpus[0].pci_bus_id, 300)
            assert recovery.load().is_dirty() is False

            # Router was resumed cleanly so requests succeed again
            async with httpx.AsyncClient(timeout=5.0) as http:
                r = await http.post(
                    f"http://127.0.0.1:{router_port}/v1/chat/completions",
                    json={"model": "bench-config", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200

            # Performance Matrix query surfaces completed rows cleanly
            matrix_rows = await query_local_matrix_rows(db, hw)
            assert len(matrix_rows) == 2

            # 3. Simulate SIGKILL mid-sweep: router paused + power lowered in recovery_journal.json
            await router_client.pause_all()
            recovery.record_paused_configs(["*"])
            recovery.record_power_baseline(hw.gpus[0].pci_bus_id, 350)
            power_ctrl.applied_history.clear()

            # Verify router rejects inference while paused
            async with httpx.AsyncClient(timeout=5.0) as http:
                paused_resp = await http.post(
                    f"http://127.0.0.1:{router_port}/v1/chat/completions",
                    json={"model": "bench-config", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert paused_resp.status_code == 503

            # Boot replay restores GPU wattage and resumes paused router configs!
            replay_report = await recovery.replay(
                power_restorer=lambda pci, w: power_ctrl.set_power_limit(hw, pci, w),
                router_resumer=lambda _slots: router_client.resume_all(),
            )
            assert replay_report.was_dirty is True
            assert replay_report.errors == []
            assert power_ctrl.applied_history == [(hw.gpus[0].pci_bus_id, 350)]

            async with httpx.AsyncClient(timeout=5.0) as http:
                resumed_resp = await http.post(
                    f"http://127.0.0.1:{router_port}/v1/chat/completions",
                    json={"model": "bench-config", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert resumed_resp.status_code == 200
    finally:
        lifecycle.stop()
