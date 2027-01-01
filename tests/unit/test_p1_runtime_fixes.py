"""Priority 1 daemon / router / worker / CLI runtime regression tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from typer.testing import CliRunner

from chassis.cli.main import app as cli_app
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ApiRole,
    ConfigRuntime,
    EphemeralWorkerRecord,
    LoadedLora,
    ModelArtifact,
    ModelFamiliesConfig,
    ModelFamilyRecord,
    RolesConfig,
    RunConfig,
)
from chassis.core.recovery import RecoveryReport
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.hardware.probe import probe_hardware
from chassis.router.client import RouterClient, RouterEvent
from chassis.worker.nvml_barrier import wait_for_nvml_vram_release
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import FakeRunningProcess, make_single_3090_nvml


def _make_state(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(probe_hardware(nvml_backend=make_single_3090_nvml()))
    store.save_roles(
        RolesConfig(
            roles=[
                ApiRole(id="coding", label="Coding", config_id=None),
                ApiRole(id="chatting", label="Chatting", config_id=None),
            ]
        )
    )
    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )
    return ws, store, app.state.chassis


def _stub_leases_and_resume(state):
    state.lease_manager.list_leases = lambda: []
    state.router_client.resume_config = AsyncMock()
    state.router_client.resume_all = AsyncMock()


# ---------------------------------------------------------------------------
# 1. Boot pause replay / manual pause
# ---------------------------------------------------------------------------


def test_manual_pause_not_unpaused_by_router_event(tmp_path: Path) -> None:
    _ws, _store, state = _make_state(tmp_path)
    _stub_leases_and_resume(state)
    state._pending_boot_pause_replay = False
    state.recovery.record_paused_configs(["cfg-manual"])

    asyncio.run(state._on_router_event(RouterEvent(event_type="logData", data={"raw": "hi"})))

    assert state.recovery.load().paused_configs == ["cfg-manual"]
    state.router_client.resume_config.assert_not_called()
    state.router_client.resume_all.assert_not_called()


def test_pending_boot_pause_replay_replays_once_and_clears(tmp_path: Path) -> None:
    _ws, _store, state = _make_state(tmp_path)
    _stub_leases_and_resume(state)
    state._pending_boot_pause_replay = True
    state.recovery.record_paused_configs(["cfg-boot"])

    asyncio.run(state._on_router_event(RouterEvent(event_type="logData", data={"raw": "hi"})))

    assert state.recovery.load().paused_configs == []
    assert state._pending_boot_pause_replay is False
    state.router_client.resume_config.assert_awaited_once_with("cfg-boot")

    # Second event: no further replay.
    state.router_client.resume_config.reset_mock()
    asyncio.run(state._on_router_event(RouterEvent(event_type="logData", data={"raw": "hi"})))
    state.router_client.resume_config.assert_not_called()


def test_clean_ephemeral_worker_uses_target_gpu_uuids(tmp_path: Path) -> None:
    _ws, _store, state = _make_state(tmp_path)
    captured: dict = {}

    async def fake_replay(**kwargs):
        captured.update(kwargs)
        return RecoveryReport()

    state.recovery.replay = fake_replay  # type: ignore[method-assign]
    state.plugin_manager.load_all = lambda *a, **k: None
    state.lease_manager.start = lambda: None
    state.egress_watchdog.start = AsyncMock(return_value=None)

    async def _run_startup() -> None:
        try:
            await state.startup(start_telemetry=False, start_router_sse=False)
        finally:
            await state.db.close()

    asyncio.run(_run_startup())
    cleaner = captured["ephemeral_worker_cleaner"]

    with patch("chassis.worker.nvml_barrier.wait_for_nvml_vram_release") as wait_mock:
        wait_mock.return_value = MagicMock()
        asyncio.run(
            cleaner(
                EphemeralWorkerRecord(worker_id="w1", pid=999999, gpu_uuids=["GPU-abc"])
            )
        )
    assert wait_mock.call_count == 1
    args, kwargs = wait_mock.call_args
    assert args[0] == {999999}
    assert kwargs["target_gpu_uuids"] == ["GPU-abc"]
    assert "gpu_uuids" not in kwargs


# ---------------------------------------------------------------------------
# 2. modelStatus list preservation
# ---------------------------------------------------------------------------


def test_process_sse_payload_preserves_model_status_list() -> None:
    client = RouterClient(base_url="http://127.0.0.1:1")
    payload = json.dumps(
        {
            "type": "modelStatus",
            "data": json.dumps([{"id": "cfg1", "state": "ready"}, {"id": "cfg2", "state": "loaded"}]),
        }
    )
    event = asyncio.run(client.process_sse_payload(None, payload))
    assert event is not None
    assert event.event_type == "modelStatus"
    assert isinstance(event.data["data"], list)
    assert event.data["data"][0] == {"id": "cfg1", "state": "ready"}
    assert client.state.model_states == {"cfg1": "ready", "cfg2": "loaded"}


def test_model_status_list_event_triggers_apply_config_power(tmp_path: Path, monkeypatch) -> None:
    _ws, _store, state = _make_state(tmp_path)
    _stub_leases_and_resume(state)
    calls: list[str] = []

    async def fake_apply(_state, config_id):
        calls.append(config_id)

    monkeypatch.setattr("chassis.daemon.routes.router.apply_config_power", fake_apply)

    client = RouterClient(base_url="http://127.0.0.1:1")
    client._on_event = state._on_router_event
    asyncio.run(
        client.process_sse_payload(
            None,
            json.dumps(
                {"type": "modelStatus", "data": json.dumps([{"id": "cfg1", "state": "starting"}])}
            ),
        )
    )
    assert calls == ["cfg1"]


def test_process_sse_payload_dict_data_unchanged() -> None:
    client = RouterClient(base_url="http://127.0.0.1:1")
    event = asyncio.run(
        client.process_sse_payload(
            None, json.dumps({"type": "modelStatus", "data": {"id": "cfg1", "state": "ready"}})
        )
    )
    assert event is not None
    assert event.data == {"id": "cfg1", "state": "ready"}


# ---------------------------------------------------------------------------
# 3. NVML graphics query unsupported
# ---------------------------------------------------------------------------


def test_nvml_barrier_tolerates_graphics_query_failure() -> None:
    backend = make_single_3090_nvml()
    backend.gpus[0].compute_procs = []
    backend.gpus[0].graphics_procs = [FakeRunningProcess(pid=42, usedGpuMemory=1)]

    def boom(handle):
        raise RuntimeError("Not Supported")

    backend.nvmlDeviceGetGraphicsRunningProcesses = boom  # type: ignore[method-assign]
    result = wait_for_nvml_vram_release({42}, nvml_backend=backend, timeout_s=1.0)
    assert result.released is True
    assert result.error is None


def test_nvml_barrier_graphics_proc_still_blocks() -> None:
    backend = make_single_3090_nvml()
    backend.gpus[0].graphics_procs = [FakeRunningProcess(pid=42, usedGpuMemory=1)]
    result = wait_for_nvml_vram_release({42}, nvml_backend=backend, timeout_s=0.2)
    assert result.released is False
    assert result.timed_out is True


# ---------------------------------------------------------------------------
# 4. init --workspace-only preserves auth keys
# ---------------------------------------------------------------------------


def test_init_workspace_only_preserves_router_keys(tmp_path: Path) -> None:
    runner = CliRunner()
    home = tmp_path / "home"
    res = runner.invoke(cli_app, ["init", "--workspace-only", "--chassis-home", str(home)])
    assert res.exit_code == 0, res.output
    ws = Workspace(home)
    _raw, hashed = SecretsStore(ws).add_router_api_key(plaintext_key="chs_user_key_123")
    assert hashed in SecretsStore(ws).load_auth_keys()

    res = runner.invoke(cli_app, ["init", "--workspace-only", "--chassis-home", str(home)])
    assert res.exit_code == 0, res.output
    assert hashed in SecretsStore(ws).load_auth_keys()


# ---------------------------------------------------------------------------
# 5. config show --launch-spec resolves template, LoRA, family mmproj
# ---------------------------------------------------------------------------


def test_config_show_launch_spec_resolves_assets(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(probe_hardware(nvml_backend=make_single_3090_nvml()))

    model_path = ws.models_dir / "model.gguf"
    model_path.write_bytes(b"GGUF")
    mmproj_path = ws.models_dir / "mmproj.gguf"
    mmproj_path.write_bytes(b"GGUF")
    artifact = ModelArtifact(
        artifact_id="sha256:test123",
        name="model.gguf",
        format="gguf",
        path=str(model_path),
        size_bytes=4,
        sha256="test123",
    )
    ws.cache_dir.mkdir(parents=True, exist_ok=True)
    (ws.cache_dir / "artifacts_index.json").write_text(
        json.dumps({"schema_version": 1, "artifacts": [artifact.model_dump(mode="json")]}),
        encoding="utf-8",
    )

    template_path = ws.templates_dir / "my-tpl.jinja"
    template_path.write_text("{{ messages }}", encoding="utf-8")
    lora_path = ws.loras_dir / "adapter-a.gguf"
    lora_path.write_bytes(b"GGUF_LORA")

    store.save_model_families(
        ModelFamiliesConfig(
            families=[
                ModelFamilyRecord(
                    family_id="fam1",
                    name="Fam",
                    artifact_ids=[artifact.artifact_id],
                    default_mmproj_path=str(mmproj_path),
                )
            ]
        )
    )
    store.save_config(
        RunConfig(
            config_id="cfg-assets",
            artifact_id=artifact.artifact_id,
            engine_component="llama.cpp:baseline",
            runtime=ConfigRuntime(
                chat_template_id="my-tpl",
                loaded_loras=[LoadedLora(id=0, lora_id="adapter-a")],
            ),
        )
    )

    res = CliRunner().invoke(
        cli_app,
        ["config", "show", "cfg-assets", "--launch-spec", "--chassis-home", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    argv = json.loads(res.output)["argv"]

    def _after(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert _after("--chat-template-file") == str(template_path.resolve())
    assert _after("--lora") == str(lora_path.resolve())
    assert _after("--mmproj") == str(mmproj_path.resolve())
