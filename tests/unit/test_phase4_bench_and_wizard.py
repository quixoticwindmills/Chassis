"""Unit tests for Phase 4.2b: Benchmark Spec Parity & Wizard Polish."""

from __future__ import annotations

import asyncio
import shutil
import stat
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from textual.widgets import Checkbox, Input

from chassis.bench.probes import DEFAULT_FILL_CURVE_RATIOS, FillCurvePoint, run_fill_curve_probe
from chassis.bench.runner import BenchmarkRunner, _expand_tuning_knob_variants
from chassis.cli.wizard.app import ChassisWizardApp
from chassis.cli.wizard.state import WizardConfig, apply_wizard_config
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    KvQuant,
    RunConfig,
    SettingsConfig,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.engines.registry import build_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import inspect_gguf_artifact
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

FAKE_ENGINE_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_engine_server.py"


def _make_fake_engine_wrapper(tmp_path: Path) -> Path:
    d = tmp_path / "bin_engine"
    d.mkdir(parents=True, exist_ok=True)
    copied = d / FAKE_ENGINE_SCRIPT.name
    shutil.copy2(FAKE_ENGINE_SCRIPT, copied)
    wrapper = d / "llama-server"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"sys.argv[0] = {str(copied)!r}\n"
        f"runpy.run_path({str(copied)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def _setup_bench_env(tmp_path: Path) -> tuple[Workspace, ConfigStore, Any, Any, RunConfig]:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_settings(SettingsConfig())
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)
    gguf = write_synthetic_gguf(tmp_path / "model.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    slot = RunConfig(
        config_id="bench-p4",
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
        runtime=ConfigRuntime(n_ctx=8192, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
    )
    store.save_config(slot)
    return ws, store, hw, artifact, slot


@pytest.mark.asyncio
async def test_fill_curve_probe_default_points_and_clamping() -> None:
    seen: list[tuple[float, int]] = []

    async def _eval(ratio: float, prompt_tokens: int) -> FillCurvePoint:
        seen.append((ratio, prompt_tokens))
        return FillCurvePoint(
            fill_ratio=ratio,
            prompt_tokens=prompt_tokens,
            prefill_tps=1000.0 - (ratio * 200.0),
            decode_tps=50.0 - (ratio * 10.0),
            ttft_ms=100.0 + (ratio * 400.0),
            peak_vram_mib=int(8000 + ratio * 6000),
        )

    points = await run_fill_curve_probe(n_ctx=4096, evaluator=_eval, gen_tokens=128)
    assert len(points) == 5
    assert tuple(p.fill_ratio for p in points) == DEFAULT_FILL_CURVE_RATIOS
    # Every prompt must stay within n_ctx - gen_tokens - 16
    assert all(p.prompt_tokens <= 4096 - 128 - 16 for p in points)
    assert points[-1].peak_vram_mib > points[0].peak_vram_mib
    assert [r for r, _ in seen] == list(DEFAULT_FILL_CURVE_RATIOS)


@pytest.mark.asyncio
async def test_mode_b_speed_floor_early_stopping_and_sweet_spot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, hw, artifact, slot = _setup_bench_env(tmp_path)
    fake_engine_bin = _make_fake_engine_wrapper(tmp_path)

    # Custom profile with 3 context ladder steps and no sanity gate for speed
    profile_path = ws.bench_profiles_dir / "mode_b_test.yaml"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(
        "name: mode_b_test\n"
        "warmup_tokens: 0\n"
        "gen_tokens: 16\n"
        "passes: 1\n"
        "concurrencies: [1]\n"
        "context_ladder: [8192, 16384, 32768]\n"
        "run_sanity_gate: false\n",
        encoding="utf-8",
    )

    # Return decode speeds: 8192 -> 60 tps, 16384 -> 42 tps, 32768 -> 20 tps
    # With speed_floor_tps=45, 8192 passes (sweet spot), 16384 fails -> stops early, 32768 skipped!
    decode_by_call = iter([60.0, 42.0, 20.0])

    async def _fake_sse(**_kwargs: Any) -> Any:
        from chassis.bench.sse_metrics import SseMetricResult

        dec = next(decode_by_call)
        return SseMetricResult(
            prompt_tokens=100,
            client_ttft_ms=50.0,
            client_effective_prefill_tps=500.0,
            client_decode_tps=dec,
            client_wall_tps=dec * 0.9,
            generated_tokens=16,
            output_text="ok",
        )

    monkeypatch.setattr("chassis.bench.runner.measure_sse_completion", _fake_sse)

    fake_lease_mgr = AsyncMock()
    fake_lease_mgr.acquire.return_value = {"lease_id": "lease-bench-1"}
    fake_lease_mgr.release.return_value = True

    async with Database(ws.db_path) as db:
        await db.migrate()
        runner = BenchmarkRunner(
            workspace=ws,
            db=db,
            config_store=store,
            recovery=RecoveryJournalManager(ws),
            nvml_backend=make_single_3090_nvml(),
            lease_manager=fake_lease_mgr,
        )
        run_id = await runner.create_sweep_run(
            config=slot,
            artifact=artifact,
            engine_version="b5000",
            mode="speed_floor",
            profile_name="mode_b_test",
            speed_floor_tps=45.0,
        )
        summary = await runner.execute_run(
            run_id=run_id,
            config=slot,
            artifact=artifact,
            adapter=build_registry().get("llama.cpp:baseline"),
            binary_path=fake_engine_bin,
            hw=hw,
            prefer_systemd=False,
            pause_router=False,
        )
        assert summary["status"] == "completed"
        assert summary["stopped_early"] is True
        assert summary["sweet_spot_n_ctx"] == 8192
        assert summary["sweet_spot_decode_tps"] == pytest.approx(60.0)
        assert summary["completed_trials"] == 2

        trials = await BenchmarkRepository(db).list_trials(run_id)
        assert trials[0]["status"] == "passed"
        assert trials[1]["status"] == "passed"
        assert trials[2]["status"] == "skipped"
        assert "speed floor" in (trials[2]["error_reason"] or "").lower()

        fake_lease_mgr.acquire.assert_awaited_once()
        assert fake_lease_mgr.acquire.call_args.kwargs["owner"] == "chassis:bench"
        fake_lease_mgr.release.assert_awaited_once_with("lease-bench-1", reason="bench_complete")


@pytest.mark.asyncio
async def test_warmup_tokens_and_concurrency_gt_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, hw, artifact, slot = _setup_bench_env(tmp_path)
    fake_engine_bin = _make_fake_engine_wrapper(tmp_path)

    profile_path = ws.bench_profiles_dir / "conc_test.yaml"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(
        "name: conc_test\n"
        "warmup_tokens: 16\n"
        "gen_tokens: 24\n"
        "passes: 1\n"
        "concurrencies: [3]\n"
        "fill_ratios: [0.10]\n"
        "run_sanity_gate: false\n",
        encoding="utf-8",
    )

    max_tokens_seen: list[int] = []
    in_flight = 0
    peak_in_flight = 0

    async def _fake_sse(**kwargs: Any) -> Any:
        nonlocal in_flight, peak_in_flight
        from chassis.bench.sse_metrics import SseMetricResult

        max_tokens_seen.append(int(kwargs.get("max_tokens", 0)))
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return SseMetricResult(
            prompt_tokens=100,
            client_ttft_ms=20.0,
            client_effective_prefill_tps=400.0,
            client_decode_tps=50.0,
            client_wall_tps=45.0,
            generated_tokens=24,
            output_text="ok",
        )

    monkeypatch.setattr("chassis.bench.runner.measure_sse_completion", _fake_sse)

    async with Database(ws.db_path) as db:
        await db.migrate()
        runner = BenchmarkRunner(
            workspace=ws,
            db=db,
            config_store=store,
            recovery=RecoveryJournalManager(ws),
            nvml_backend=make_single_3090_nvml(),
        )
        run_id = await runner.create_sweep_run(
            config=slot,
            artifact=artifact,
            engine_version="b5000",
            mode="target_ctx",
            profile_name="conc_test",
        )
        summary = await runner.execute_run(
            run_id=run_id,
            config=slot,
            artifact=artifact,
            adapter=build_registry().get("llama.cpp:baseline"),
            binary_path=fake_engine_bin,
            hw=hw,
            prefer_systemd=False,
            pause_router=False,
        )
        assert summary["status"] == "completed"
        # First call is warmup (max_tokens=16), next 3 calls are concurrent timed pass (max_tokens=24)
        assert max_tokens_seen == [16, 24, 24, 24]
        assert peak_in_flight >= 2


def test_expand_tuning_knob_variants() -> None:
    adapter = build_registry().get("llama.cpp:baseline")
    variants = _expand_tuning_knob_variants(adapter, "exhaustive")
    assert len(variants) >= 1
    assert isinstance(variants[0], dict)


@pytest.mark.asyncio
async def test_power_sandbox_screen_skips_hidden_validation_when_disabled() -> None:
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    cfg = WizardConfig(power_enabled=False, power_psu_cap_w=None)
    wizard = ChassisWizardApp(initial_config=cfg, no_anim=True, nvml_backend=nvml)
    wizard.hardware = hw

    async with wizard.run_test(size=(120, 44)) as pilot:
        await wizard.push_screen("power_sandbox")
        await pilot.pause(0.1)
        assert wizard.screen.__class__.__name__ == "PowerSandboxScreen"
        # Populate invalid PSU cap in the hidden input while power checkbox is unchecked
        assert wizard.screen.query_one("#chk-power", Checkbox).value is False
        wizard.screen.query_one("#input-psu-cap", Input).value = "invalid-watts"
        await pilot.click("#btn-next")
        await pilot.pause(0.1)
        # Must NOT block submission when power tuning is disabled
        assert wizard.screen.__class__.__name__ == "NetworkingScreen"
        assert wizard.wizard_config.power_enabled is False


@pytest.mark.asyncio
async def test_wizard_config_provision_local_field_and_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_cfg = WizardConfig()
    assert default_cfg.provision_local is False

    provision_calls: list[str] = []

    async def _fake_uv(**_kwargs: Any) -> Any:
        from chassis.engines.provisioner import ProvisionTaskResult

        provision_calls.append("uv")
        return ProvisionTaskResult(task_id="uv", label="uv", status="skipped", detail="ok")

    async def _fake_build(comp_id: str, *_args: Any, **_kwargs: Any) -> Any:
        from chassis.engines.provisioner import ProvisionTaskResult

        provision_calls.append(comp_id)
        return ProvisionTaskResult(task_id=comp_id, label=comp_id, status="skipped", detail="ok")

    monkeypatch.setattr("chassis.cli.wizard.state.ensure_uv_installed", _fake_uv)
    monkeypatch.setattr("chassis.cli.wizard.state.clone_and_build_component", _fake_build)

    cfg = WizardConfig(
        chassis_home=str(tmp_path / "wiz-prov"),
        provision_local=True,
        selected_engines=["llama.cpp:baseline"],
    )
    summary = await apply_wizard_config(cfg, nvml_backend=make_single_3090_nvml())
    assert "uv" in provision_calls
    assert "llama-swap" in provision_calls
    assert "llama.cpp:baseline" in provision_calls
    assert len(summary.provision_results) == 3
