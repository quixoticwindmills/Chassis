"""Regression tests covering critical/high bugs fixed during the working-tree audit."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from chassis.bench.sanity import run_sanity_gate
from chassis.cli.main import app as cli_app
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ComponentLock,
    ComponentVersion,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    RunConfig,
    SettingsConfig,
    UpstreamLock,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.daemon.app import DaemonState
from chassis.daemon.security import ControlPlaneSecurityMiddleware, is_lan_spa_asset
from chassis.db.engine import Database
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.ecosystem.plugins import PluginManager
from chassis.engines.registry import build_registry
from chassis.hardware.telemetry import TelemetryCollector
from chassis.library.egress_watchdog import EgressWatchdog
from chassis.router.client import RouterClient
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.router.service import RouterService
from chassis.updates.fetcher import stage_uv_venv_candidate
from chassis.updates.manager import UpdateManager


def _make_hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 3090",
                gpu_uuid="GPU-1111",
                pci_bus_id="0000:01:00.0",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                sm_major=8,
                sm_minor=6,
                sm_arch="Ampere",
                power_min_w=100,
                power_max_w=350,
                power_default_w=350,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536,
            ram_usable_mib=61440,
            ram_available_mib=49152,
        ),
    )


def test_router_service_fallback_estimates_computes_vram_and_moe_ram(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    reg = build_registry(ws)
    hw = _make_hw()

    art = ModelArtifact(
        artifact_id="art-moe",
        name="Qwen3-30B-A3B",
        path=str(ws.models_dir / "qwen3.gguf"),
        format="gguf",
        quant="Q4_K_M",
        size_bytes=16 * 1024 * 1024 * 1024,
        n_layer=48,
        n_head_kv=4,
        head_dim=128,
    )
    slot = RunConfig(
        config_id="qwen3-moe",
        status="uncalibrated",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-1111")],
            offload_strategy="moe_ram_offload",
        ),
        runtime=ConfigRuntime(
            n_ctx=16384,
            parallel=1,
            engine_config_overrides={"moe_ram_mib": 6144},
        ),
    )

    svc = RouterService(
        workspace=ws,
        config_store=store,
        registry=reg,
        router_client=RouterClient(base_url="http://127.0.0.1:1"),
        router_lifecycle=RouterLifecycleManager(ws),
        hw_provider=lambda: hw,
        artifacts_provider=lambda: {art.artifact_id: art},
    )

    estimates = svc._compute_fallback_estimates([slot], hw, {art.artifact_id: art})
    assert "qwen3-moe" in estimates
    assert estimates["qwen3-moe"]["gpu0"] > 0
    assert estimates["qwen3-moe"]["ram"] >= 6144


@pytest.mark.asyncio
async def test_daemon_shutdown_cancels_downloads_and_background_tasks_cleanly(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    state = DaemonState(workspace=ws, router_base_url="http://127.0.0.1:1")
    await state.startup(start_telemetry=False, start_router_sse=False)

    # Inject a fake active download job and verify shutdown calls cancel_or_remove
    fake_job = SimpleNamespace(job_id="dl-123", status="downloading")
    state.download_manager.list_jobs = lambda: [fake_job]  # type: ignore[method-assign]
    cancel_mock = AsyncMock(return_value=True)
    state.download_manager.cancel_or_remove = cancel_mock  # type: ignore[method-assign]

    cancelled = False

    async def _hang() -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    task = asyncio.create_task(_hang())
    state.background_tasks.add(task)
    await asyncio.sleep(0)

    await state.shutdown()
    cancel_mock.assert_awaited_once_with("dl-123")
    assert cancelled is True
    assert task.done()


def test_apply_settings_change_updates_registry_python_hooks(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    state = DaemonState(workspace=ws, router_base_url="http://127.0.0.1:1")

    old = SettingsConfig(allow_engine_python_hooks=False)
    new = SettingsConfig(allow_engine_python_hooks=True)
    assert state.registry._allow_python_hooks is False
    state.apply_settings_change(old, new)
    assert state.registry._allow_python_hooks is True


def test_cli_bench_share_exports_with_tuple_artifact_map(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(_make_hw())

    art_path = ws.models_dir / "model-a.gguf"
    art_path.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
    art = ModelArtifact(
        artifact_id="art-a",
        name="Qwen3-8B",
        path=str(art_path),
        format="gguf",
        quant="Q4_K_M",
        size_bytes=art_path.stat().st_size,
        sha256="deadbeef1234",
        content_sha256="deadbeef1234",
    )
    (ws.cache_dir / "artifacts_index.json").write_text(
        json.dumps({"schema_version": 1, "artifacts": [art.model_dump(mode="json")]}),
        encoding="utf-8",
    )

    async def _seed_db() -> None:
        async with Database(ws.db_path) as db:
            await db.migrate()
            repo = BenchmarkRepository(db)
            await repo.create_run(
                run_id="run-1",
                mode="target_ctx",
                profile_name="quick",
                config_id="slot-a",
                artifact_sha256="deadbeef1234",
                config={},
                status="completed",
            )
            await repo.create_trial(
                trial_id="t-1",
                run_id="run-1",
                seq=1,
                engine_component="llama.cpp:baseline",
                engine_version="b5000",
                offload_strategy="vram_only",
                quality_shortcuts=[],
                n_ctx=8192,
                parallel=1,
                prompt_fill_tokens=1024,
                kv_quant_k="q8_0",
                kv_quant_v="q8_0",
                status="passed",
            )
            await repo.update_trial(
                "t-1",
                client_ttft_ms=120.0,
                client_effective_prefill_tps=500.0,
                client_decode_tps=42.5,
                client_wall_tps=40.0,
                sanity_passed=1,
            )

    asyncio.run(_seed_db())

    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        ["bench", "share", "--format", "csv", "--chassis-home", str(ws.root)],
    )
    assert result.exit_code == 0, result.output
    assert "Qwen3-8B" in result.output
    assert "Q4_K_M" in result.output


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink venv layout")
async def test_uv_venv_symlink_staging_and_rollback(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    reg = build_registry(ws)
    hw = _make_hw()

    # Create a confined interpreter under data/python/ that bin/python symlinks to
    py_target = ws.python_dir / "cpython-3.12" / "bin" / "python3"
    py_target.parent.mkdir(parents=True, exist_ok=True)
    py_target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py_target.chmod(0o755)

    fake_uv = tmp_path / "fake-uv"
    fake_uv.write_text(
        f"""#!/bin/sh
if [ "$1" = "venv" ]; then
    target="$4"
    mkdir -p "$target/bin"
    ln -sf "{py_target}" "$target/bin/python"
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    staged = await stage_uv_venv_candidate(
        workspace=ws,
        component="vllm:baseline",
        version="v1.0.0",
        uv_bin=str(fake_uv),
    )
    assert staged.binary_path.is_symlink()
    assert staged.binary_path.is_file()

    # Register v1.0.0 as previous_version and v2.0.0 as active_version, then rollback
    lock = UpstreamLock(
        components={
            "vllm:baseline": ComponentLock(
                repo="vllm-project/vllm",
                active_version="v2.0.0",
                previous_version="v1.0.0",
                versions={
                    "v1.0.0": ComponentVersion(
                        platform="linux-amd64",
                        asset="vllm-v1-venv",
                        url="venv://vllm/v1.0.0",
                        sha256=staged.sha256,
                        install_dir=staged.install_dir,
                        binary_relpath=staged.binary_relpath,
                    ),
                    "v2.0.0": ComponentVersion(
                        platform="linux-amd64",
                        asset="vllm-v2-venv",
                        url="venv://vllm/v2.0.0",
                        sha256=staged.sha256,
                        install_dir=staged.install_dir,
                        binary_relpath=staged.binary_relpath,
                    ),
                },
            )
        }
    )
    store.save_upstream_lock(lock)

    async with Database(ws.db_path) as db:
        await db.migrate()
        mgr = UpdateManager(
            workspace=ws,
            config_store=store,
            db=db,
            recovery=RecoveryJournalManager(ws),
            registry=reg,
        )
        res = await mgr.rollback(component="vllm:baseline", hw=hw)
        assert res["active_version"] == "v1.0.0"
        assert res["rolled_back_from"] == "v2.0.0"


@pytest.mark.asyncio
async def test_sanity_gate_respects_slot_reasoning_mode() -> None:
    seen_payloads: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            content = '{"status": "ok", "sum": 12}' if len(seen_payloads) == 1 else "Paris"
            resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        slot = RunConfig(
            config_id="non-thinking",
            artifact_id="art-1",
            engine_component="llama.cpp:baseline",
            reasoning_mode="off",
        )
        res = await run_sanity_gate(
            base_url=f"http://127.0.0.1:{port}",
            model="non-thinking",
            config=slot,
        )
        assert res.passed is True
        assert seen_payloads[0]["max_tokens"] == 48
        assert seen_payloads[1]["max_tokens"] == 16
        assert "chat_template_kwargs" not in seen_payloads[0]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_egress_watchdog_http_port_block_temp_allowlist_and_multi_ip_fallback() -> None:
    watchdog = EgressWatchdog(allowlist=["example.com"], allow_private_ips=False)
    proxy_url = await watchdog.start()
    try:
        # 1. Non-80/443 plain HTTP port MUST be blocked with 403
        async with httpx.AsyncClient(proxy=proxy_url, timeout=5.0) as client:
            resp = await client.get("http://example.com:8080/internal")
            assert resp.status_code == 403
            assert resp.headers.get("X-Chassis-Egress-Blocked") == "true"
        assert watchdog.recent_events[-1].reason == "port_not_allowed"

        # 2. Ref-counted temporary_allowlist adds & cleanly removes hosts
        assert "pypi.org" not in watchdog.effective_allowlist
        with watchdog.temporary_allowlist(["pypi.org"]):
            assert "pypi.org" in watchdog.effective_allowlist
            with watchdog.temporary_allowlist(["pypi.org"]):
                assert "pypi.org" in watchdog.effective_allowlist
            assert "pypi.org" in watchdog.effective_allowlist
        assert "pypi.org" not in watchdog.effective_allowlist

        # 3. _open_verified_connection falls back when first IP refuses connection
        srv = await asyncio.start_server(lambda _r, w: w.close(), host="127.0.0.1", port=0)
        good_port = int(srv.sockets[0].getsockname()[1])
        try:
            # First IP is a closed port/unreachable test IP or invalid address; test using monkeypatched open_connection
            attempts: list[str] = []
            orig_open = asyncio.open_connection

            async def _fake_open(host: str, port: int):
                attempts.append(host)
                if host == "2001:db8::1":
                    raise OSError("Network is unreachable")
                return await orig_open("127.0.0.1", good_port)

            orig = asyncio.open_connection
            asyncio.open_connection = _fake_open  # type: ignore[assignment]
            try:
                _r, w = await watchdog._open_verified_connection(["2001:db8::1", "93.184.216.34"], 443)
                w.close()
                await w.wait_closed()
            finally:
                asyncio.open_connection = orig  # type: ignore[assignment]
            assert attempts == ["2001:db8::1", "93.184.216.34"]
        finally:
            srv.close()
            await srv.wait_closed()
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
async def test_security_spa_asset_traversal_and_empty_scopes(tmp_path: Path) -> None:
    assert is_lan_spa_asset("/assets/app.js") is True
    assert is_lan_spa_asset("/assets/../api/v1/health") is False
    assert is_lan_spa_asset("/assets\\secret") is False

    from chassis.core.secrets import SecretsStore

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)
    captured_scope: dict = {}

    async def _dummy_app(scope, receive, send):
        captured_scope.update(scope)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    settings = SettingsConfig(
        lan_enabled=True,
        require_remote_auth=True,
        allowed_lan_hosts=["192.168.1.50"],
    )
    mw = ControlPlaneSecurityMiddleware(
        _dummy_app,
        settings_provider=lambda: settings,
        secrets_store=secrets,
    )

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/assets/index.js",
        "headers": [(b"host", b"192.168.1.50:8420")],
        "client": ("192.168.1.99", 54321),
        "state": {},
    }

    async def _receive():
        return {"type": "http.request", "body": b""}

    messages: list[dict] = []

    async def _send(msg):
        messages.append(msg)

    await mw(scope, _receive, _send)
    assert messages[0]["status"] == 200
    assert captured_scope["chassis_auth_actor"] == "anonymous_spa"
    assert captured_scope["chassis_auth_scopes"] == frozenset()


@pytest.mark.asyncio
async def test_telemetry_vram_drift_uses_compute_process_vram(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    slot = RunConfig(
        config_id="calibrated-slot",
        status="ready",
        artifact_id="art-1",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-1111")],
            observed_peak_mib={"gpu0": 10000},
            calibrated_capacities_mib={"gpu0": 11200},
        ),
    )
    store.save_config(slot)

    mib = 1024 * 1024

    class _FakeNvml:
        def __init__(self, compute_mib: int) -> None:
            self.compute_mib = compute_mib

        def nvmlInit(self) -> None:
            pass

        def nvmlShutdown(self) -> None:
            pass

        def nvmlDeviceGetCount(self) -> int:
            return 1

        def nvmlDeviceGetHandleByIndex(self, _idx: int) -> object:
            return object()

        def nvmlDeviceGetUUID(self, _h: object) -> bytes:
            return b"GPU-1111"

        def nvmlDeviceGetPciInfo(self, _h: object) -> object:
            return SimpleNamespace(busId=b"0000:01:00.0")

        def nvmlDeviceGetMemoryInfo(self, _h: object) -> object:
            # Whole-GPU VRAM is 14000 MiB (e.g. 4000 MiB display/desktop overhead)
            return SimpleNamespace(used=14000 * mib, total=24576 * mib)

        def nvmlDeviceGetComputeRunningProcesses(self, _h: object) -> list[object]:
            return [SimpleNamespace(pid=4242, usedGpuMemory=self.compute_mib * mib)]

        def __getattr__(self, _name: str):
            return lambda *_a, **_kw: None

    async with Database(ws.db_path) as db:
        await db.migrate()
        fake = _FakeNvml(compute_mib=10200)  # +2% over 10000 -> no drift despite 14000 whole-GPU
        collector = TelemetryCollector(
            db,
            SettingsConfig(vram_drift_threshold_pct=10.0),
            nvml_backend=fake,
            config_store=store,
            active_config_ids_provider=lambda: {"calibrated-slot"},
        )
        snap1 = await collector.sample_once(now_ts=1700000000)
        assert snap1.vram_drift_alerts == []

        # Now compute VRAM spikes to 12000 MiB (+20% > 10% threshold) -> alert fires!
        fake.compute_mib = 12000
        snap2 = await collector.sample_once(now_ts=1700000001)
        assert len(snap2.vram_drift_alerts) == 1
        assert snap2.vram_drift_alerts[0].live_vram_mib == 12000


def test_config_store_slot_path_and_plugin_load_resilience(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    # Colons remain permitted in config_id while traversal is rejected
    assert store.config_path("qwen3:coding").name == "qwen3:coding.yaml"
    with pytest.raises(ValueError):
        store.config_path("../escape")

    # One invalid plugin manifest id must not crash PluginManager.load_all()
    (ws.plugins_dir / "bad.json").write_text(
        json.dumps(
            {
                "id": "../bad",
                "name": "Bad",
                "version": "1.0.0",
                "chassis_api_range": ">=1.0.0",
                "ui": {"tab_label": "Bad", "route": "/bad"},
                "runtime": {"upstream_url": "http://127.0.0.1:9999"},
            }
        ),
        encoding="utf-8",
    )
    mgr = PluginManager(ws, {})
    assert mgr.load_all(daemon_port=8420) == []
