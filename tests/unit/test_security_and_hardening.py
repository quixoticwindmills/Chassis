"""Regression tests for Section 1 security hardening and Section 2 functional bug fixes."""

from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ApiRole,
    ComponentLock,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    LeaseRecord,
    RolesConfig,
    RunConfig,
    SettingsConfig,
    UpstreamLock,
    normalize_pci_bus_id,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.daemon.security import ControlPlaneSecurityMiddleware
from chassis.engines.base import LaunchSpec
from chassis.engines.registry import build_registry
from chassis.router.compiler import RouterCompileError, compile_llama_swap_config
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.worker.containment_linux import spawn_linux_contained
from chassis.worker.sandbox_linux import build_bwrap_argv
from chassis.worker.supervisor import (
    _find_artifact_by_id,
    build_worker_env,
    run_supervised_worker,
)
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import FakeRunningProcess, make_single_3090_nvml


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 3090",
                gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


@pytest.mark.asyncio
async def test_tailscale_header_rejected_from_non_loopback_peer_and_wrong_hostname(
    tmp_path: Path,
) -> None:
    """Critical Security Fix: Tailscale-User-Login MUST be ignored unless peer IP is loopback + exact host."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    settings = SettingsConfig(
        tailscale_enabled=True,
        tailscale_hostname="myrig.tail123.ts.net",
    )
    secrets = SecretsStore(ws)

    called = False

    async def inner_app(scope, receive, send):
        nonlocal called
        called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = ControlPlaneSecurityMiddleware(
        inner_app,
        settings_provider=lambda: settings,
        secrets_store=secrets,
    )

    async def _call(host: str, client_ip: str, ts_user: str = "admin@example.com") -> int:
        status_box: list[int] = []

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status_box.append(msg["status"])

        scope = {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "client": (client_ip, 54321),
            "headers": [
                (b"host", host.encode()),
                (b"tailscale-user-login", ts_user.encode()),
            ],
        }
        await mw(scope, lambda: None, _send)  # type: ignore[arg-type]
        return status_box[0]

    # 1. Wrong *.ts.net hostname MUST get 403 even if tailscale_enabled=True
    assert await _call("evil.other.ts.net", "127.0.0.1") == 403
    # 2. Correct hostname from NON-loopback peer IP spoofing Tailscale-User-Login MUST get 401!
    assert await _call("myrig.tail123.ts.net", "10.0.0.55") == 401
    # 3. Correct hostname from loopback Tailscale Serve proxy succeeds (200)
    assert await _call("myrig.tail123.ts.net", "127.0.0.1") == 200
    assert called is True


def test_cross_port_localhost_csrf_blocked_and_lan_hosts_from_settings(tmp_path: Path) -> None:
    """High Security Fix: Cross-port localhost Origin (:9999 -> :8420) MUST return 403."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_settings(
        SettingsConfig(
            lan_enabled=True,
            require_remote_auth=True,
            allowed_lan_hosts=["192.168.1.50"],
        )
    )
    secrets = SecretsStore(ws)
    secrets.set_secret("CHASSIS_ADMIN_TOKEN", "chs_admin_secret_123")

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # Cross-port localhost mutating POST -> 403 Forbidden
        bad_port = client.post(
            "/api/v1/hardware/rescan",
            headers={"Origin": "http://127.0.0.1:9999"},
        )
        assert bad_port.status_code == 403

        # Cross-port localhost WebSocket upgrade -> 4403 rejected
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "127.0.0.1:8420", "Origin": "http://127.0.0.1:3000"},
        ):
            pass

        # LAN host from settings.json requires Bearer auth on /api/* (401 without, 200 with admin token)
        lan_no_auth = client.get("/api/v1/health", headers={"Host": "192.168.1.50:8420"})
        assert lan_no_auth.status_code == 401

        # Public SPA shell loads on allowed LAN host so the browser can prompt for CHASSIS_ADMIN_TOKEN
        lan_spa = client.get("/", headers={"Host": "192.168.1.50:8420"})
        assert lan_spa.status_code == 200

        lan_authed = client.get(
            "/api/v1/health",
            headers={
                "Host": "192.168.1.50:8420",
                "Authorization": "Bearer chs_admin_secret_123",
            },
        )
        assert lan_authed.status_code == 200

        # LAN WebSocket rejects without auth, succeeds with chassis-auth.<token> subprotocol
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "192.168.1.50:8420", "Origin": "http://192.168.1.50:8420"},
        ):
            pass

        with client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "192.168.1.50:8420", "Origin": "http://192.168.1.50:8420"},
            subprotocols=["chassis-auth.chs_admin_secret_123"],
        ) as ws_conn:
            hello = ws_conn.receive_json()
            assert hello["type"] == "hello"


def test_secrets_unescaping_pci_strict_validation_slot_id_and_local_binary(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)

    # Quote & backslash roundtrip in secrets.env
    tricky = 'p@ss"with\\slashes"and\\end'
    secrets.set_secret("COMPLEX_KEY", tricky)
    assert secrets.get_secret("COMPLEX_KEY") == tricky

    # Atomic 0600 auth.yaml backup
    secrets.add_router_api_key("chs_test")
    bak = secrets.backup_auth_yaml()
    assert bak is not None
    if os.name == "posix":
        assert (bak.stat().st_mode & 0o777) == 0o600

    # Strict PCI bus ID normalization & rejection
    assert normalize_pci_bus_id("0000:1:2.0") == "0000:01:02.0"
    with pytest.raises(ValueError, match="Invalid PCI bus ID"):
        normalize_pci_bus_id("foo:bar:baz")

    # RunConfig.config_id path traversal rejection inside Pydantic
    with pytest.raises(ValidationError):
        RunConfig(config_id="../escape", artifact_id="sha256:1", engine_component="llama.cpp:baseline")

    # External local_binary override in upstream.lock.json
    custom_bin = tmp_path / "custom-llama-server"
    custom_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    lock = UpstreamLock(
        components={"llama.cpp:custom": ComponentLock(local_binary=str(custom_bin))}
    )
    assert ws.resolve_component_binary(lock, "llama.cpp:custom") == custom_bin.resolve()


def test_worker_env_denylist_bwrap_hardening_and_empty_argv_guard(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _hw()

    for bad_key in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "SESSION_COOKIE", "MY_API_KEY_V2", "DB_PASS_HASH"):
        slot = RunConfig(
            config_id="s1",
            artifact_id="sha256:1",
            engine_component="llama.cpp:baseline",
            runtime=ConfigRuntime(extra_env={bad_key: "bad"}),
        )
        with pytest.raises(ValueError, match="Disallowed worker environment variable"):
            build_worker_env(slot, hw, ws, LaunchSpec(argv=["true"]))

    with pytest.raises(ValueError, match="must not be empty"):
        spawn_linux_contained([], env={}, config_id="s1", port=8080, prefer_systemd=False)

    if os.name == "posix" and (Path("/usr/bin/bwrap").exists() or Path("/bin/bwrap").exists()):
        sock_dir = tmp_path / "sock"
        sock_dir.mkdir()
        argv = build_bwrap_argv(
            engine_argv=["/bin/true"],
            inner_port=18080,
            sock_dir=sock_dir,
            workspace=ws,
            ro_bind_paths=[],
            shm_size_bytes=512 * 1024 * 1024,
        )
        assert "--unshare-pid" in argv
        assert "--unshare-uts" in argv
        assert "--cap-drop" in argv and "ALL" in argv
        assert "--size" in argv


@pytest.mark.asyncio
async def test_nvml_barrier_timeout_returns_nonzero_and_non_gguf_cli_resolver(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    # Non-GGUF artifact inside zero-copy external root MUST be resolved by _find_artifact_by_id
    ext_root = tmp_path / "ext_models"
    ext_root.mkdir()
    basalt_file = ext_root / "qwen4.basalt"
    basalt_file.write_bytes(b"BASALT_DATA")
    store.save_settings(SettingsConfig(external_model_roots=[str(ext_root)]))

    from chassis.library.artifacts import ArtifactRegistry

    scanned = ArtifactRegistry(ws, store).scan(compute_sha256=False)
    assert len(scanned) == 1
    resolved = _find_artifact_by_id(ws, store, scanned[0].artifact_id)
    assert resolved.format == "basalt"
    assert resolved.path == str(basalt_file.resolve())

    # NVML barrier timeout MUST return non-zero exit code (125), never 0!
    nvml = make_single_3090_nvml()
    hw = _hw()
    sleeper = tmp_path / "sleeper"
    sleeper.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n", encoding="utf-8")
    sleeper.chmod(sleeper.stat().st_mode | stat.S_IXUSR)

    slot = RunConfig(
        config_id="timeout-slot",
        artifact_id=resolved.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)]
        ),
    )

    stop_ev = asyncio.Event()

    def _on_started(handle) -> None:
        # Leave PID stuck in FakeNVML forever so barrier times out!
        nvml.gpus[0].compute_procs.append(FakeRunningProcess(pid=handle.pid, usedGpuMemory=1_000_000))
        stop_ev.set()

    res = await run_supervised_worker(
        workspace=ws,
        config=slot,
        artifact=resolved,
        adapter=build_registry().get("llama.cpp:baseline"),
        binary_path=sleeper,
        port=19999,
        hw=hw,
        prefer_systemd=False,
        nvml_timeout_s=0.15,
        nvml_backend=nvml,
        external_stop_event=stop_ev,
        on_started=_on_started,
    )
    assert res.nvml_result is not None
    assert res.nvml_result.timed_out is True
    assert res.exit_code == 125


@pytest.mark.asyncio
async def test_compiler_dangling_roles_systemd_oompolicy_and_orphaned_lease_cleanup(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _hw()

    slot = RunConfig(
        config_id="s1",
        status="ready",
        artifact_id="sha256:1",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)],
            calibrated_capacities_mib={"gpu0": 8000},
        ),
    )

    # Dangling role target MUST raise RouterCompileError
    bad_roles = RolesConfig(roles=[ApiRole(id="coder", label="Coder", config_id="nonexistent-alias")])
    with pytest.raises(RouterCompileError, match="Dangling role target"):
        compile_llama_swap_config(workspace=ws, hw=hw, configs=[slot], roles=bad_roles)

    # systemd user unit MUST include OOMPolicy=continue
    unit_text = RouterLifecycleManager(ws).render_systemd_user_unit(Path("/usr/bin/llama-swap"))
    assert "OOMPolicy=continue" in unit_text

    # Daemon startup crash replay MUST terminate orphaned ephemeral_worker PID recorded in recovery_journal!
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        RecoveryJournalManager(ws).record_lease(
            LeaseRecord(
                lease_id="orphan-lease",
                mode="ephemeral_worker",
                owner="plugin:chariot",
                target_config_id="s1",
                target_pools=["gpu0"],
                expires_at="2026-12-21T12:00:00Z",
                worker_pid=orphan.pid,
            )
        )
        app = create_app(
            workspace=ws,
            nvml_backend=make_single_3090_nvml(),
            config_validator=validate_llama_swap_yaml,
            start_telemetry=False,
            start_router_sse=False,
        )
        await app.state.chassis.startup(start_telemetry=False, start_router_sse=False)
        orphan.wait(timeout=3.0)
        assert orphan.poll() is not None
        assert app.state.chassis.boot_recovery_report is not None
        assert "orphan-lease" in app.state.chassis.boot_recovery_report.cleaned_leases
        await app.state.chassis.shutdown()
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait(timeout=2.0)

    # RouterClient.health() MUST NOT treat HTTP 401 as healthy
    from chassis.router.client import RouterClient

    transport = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "unauthorized"}))
    rc = RouterClient(base_url="http://127.0.0.1:8080")
    rc._make_client = lambda timeout=None: httpx.AsyncClient(  # type: ignore[method-assign]
        base_url="http://127.0.0.1:8080", transport=transport
    )
    assert await rc.health() is False
