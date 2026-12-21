"""Integration tests for decoupled sibling llama-swap, daemon restart isolation, staged reload, and security."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import stat
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    RigMode,
    RolesConfig,
    SettingsConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
    VirtualAlias,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.router.compiler import compile_llama_swap_config, make_llama_swap_validator
from chassis.router.lifecycle import RouterLifecycleManager
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml

FAKE_SWAP_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_llama_swap.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_fake_llama_swap_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "router_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "fake_llama_swap.py"
    shutil.copy2(FAKE_SWAP_SCRIPT, script)
    wrapper = bin_dir / "llama-swap"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"sys.argv[0] = {str(script)!r}\n"
        f"runpy.run_path({str(script)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


async def _wait_router_ready(port: int, timeout_s: float = 6.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=1.0) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError(f"FakeLlamaSwap on {port} did not start within {timeout_s}s")


@pytest.mark.asyncio
async def test_decoupled_router_role_resolution_staged_reload_and_daemon_restart(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    router_port = _free_port()
    store.save_settings(SettingsConfig(router_port=router_port))

    nvml = make_heterogeneous_dual_nvml()
    fake_swap_bin = _make_fake_llama_swap_bin(tmp_path)

    # Create initial slot + VirtualAlias + RoleAlias modes
    slot1 = SlotConfig(
        slot_id="qwen4-35b-gpu1",
        status="ready",
        artifact_id="sha256:qwen4",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu1",
                    pci_bus_id=nvml.gpus[1].pci_bus_id,
                    gpu_uuid=nvml.gpus[1].uuid,
                )
            ],
            calibrated_capacities_mib={"gpu1": 22000},
        ),
        runtime=SlotRuntime(strip_params=["top_p"]),
        virtual_aliases=[
            VirtualAlias(
                alias_id="qwen4-35b:coding",
                set_params={
                    "chat_template_kwargs": {"enable_thinking": True},
                    "lora": [{"id": 0, "scale": 0.85}],
                },
            ),
            VirtualAlias(
                alias_id="qwen4-35b:thinking",
                set_params={"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}},
            ),
        ],
    )
    roles = RolesConfig(
        active_mode="daily_driver",
        modes={
            "daily_driver": RigMode(label="Daily", roles={"coder": "qwen4-35b:coding", "default": "qwen4-35b:thinking"}),
            "max_throughput": RigMode(label="Max", roles={"coder": "qwen4-35b:thinking", "default": "qwen4-35b:coding"}),
        },
    )
    store.save_slot(slot1)
    store.save_roles(roles)

    # Compile initial config & launch decoupled sibling FakeLlamaSwap
    from chassis.hardware.probe import probe_hardware

    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)
    compiled = compile_llama_swap_config(workspace=ws, hw=hw, slots=[slot1], roles=roles)
    ws.llama_swap_yaml.write_text(compiled.yaml_text, encoding="utf-8")

    lifecycle = RouterLifecycleManager(ws, store.load_settings())
    proc_info = lifecycle.ensure_running(fake_swap_bin, ws.llama_swap_yaml)
    assert proc_info.running is True
    router_pid = proc_info.pid

    try:
        await _wait_router_ready(router_port)

        # Boot Daemon #1 attached to the sibling router
        app1 = create_app(
            workspace=ws,
            nvml_backend=nvml,
            router_base_url=f"http://127.0.0.1:{router_port}",
            config_validator=make_llama_swap_validator(fake_swap_bin),
            start_telemetry=False,
            start_router_sse=True,
        )
        await app1.state.chassis.startup(start_telemetry=False, start_router_sse=True)

        # Wait briefly for /api/events SSE subscriber to connect
        for _ in range(40):
            if app1.state.chassis.router_client.state.connected:
                break
            await asyncio.sleep(0.05)
        assert app1.state.chassis.router_client.state.connected is True

        async with httpx.AsyncClient(timeout=5.0) as router_http:
            # 1. Verify RoleAlias (`coder`) resolves through VirtualAlias (`qwen4-35b:coding`) to setParamsByID + stripParams!
            r = await router_http.post(
                f"http://127.0.0.1:{router_port}/v1/chat/completions",
                json={"model": "coder", "top_p": 0.99, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["resolved_slot"] == "qwen4-35b-gpu1"
            assert "top_p" not in body["rewritten_payload"]
            assert body["rewritten_payload"]["chat_template_kwargs"] == {"enable_thinking": True}
            assert body["rewritten_payload"]["lora"] == [{"id": 0, "scale": 0.85}]

            # 2. Verify live mode switch via Daemon API (`POST /api/v1/modes/max_throughput/activate`)
            transport1 = httpx.ASGITransport(app=app1)
            async with httpx.AsyncClient(
                transport=transport1, base_url="http://127.0.0.1:8420"
            ) as daemon_http:
                m_resp = await daemon_http.post("/api/v1/modes/max_throughput/activate")
                assert m_resp.status_code == 200
                assert m_resp.json()["live_switched"] is True

            r2 = await router_http.post(
                f"http://127.0.0.1:{router_port}/v1/chat/completions",
                json={"model": "coder", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r2.json()["rewritten_payload"]["chat_template_kwargs"]["preserve_thinking"] is True

            # 3. Verify staged reload deferral while an in-flight SSE stream is running,
            #    AND auto-promotion as soon as the stream completes!
            async def _long_stream() -> list[str]:
                lines: list[str] = []
                async with router_http.stream(
                    "POST",
                    f"http://127.0.0.1:{router_port}/v1/chat/completions",
                    json={
                        "model": "coder",
                        "stream": True,
                        "delay_ms": 600,
                        "messages": [{"role": "user", "content": "stream"}],
                    },
                ) as sresp:
                    assert sresp.status_code == 200
                    async for line in sresp.aiter_lines():
                        if line.startswith("data: "):
                            lines.append(line)
                return lines

            stream_task = asyncio.create_task(_long_stream())

            # Wait for SSE event to report in_flight_requests > 0
            for _ in range(40):
                if app1.state.chassis.router_client.state.in_flight_requests > 0:
                    break
                await asyncio.sleep(0.02)
            assert app1.state.chassis.router_client.state.in_flight_requests > 0

            # Modify slot and apply while stream is active -> MUST stage in pending.yaml!
            slot1.scheduling.ttl_seconds = 1234
            store.save_slot(slot1)
            async with httpx.AsyncClient(
                transport=transport1, base_url="http://127.0.0.1:8420"
            ) as daemon_http:
                apply_resp = await daemon_http.post("/api/v1/router/apply", json={"force": False})
                assert apply_resp.status_code == 200
                assert apply_resp.json()["status"] == "staged"
                assert ws.llama_swap_pending_yaml.exists()
                assert "ttl: 1234" not in ws.llama_swap_yaml.read_text(encoding="utf-8")

            # Wait for stream to complete -> daemon auto-promotes pending.yaml!
            stream_lines = await stream_task
            assert stream_lines[-1] == "data: [DONE]"

            for _ in range(40):
                if not ws.llama_swap_pending_yaml.exists():
                    break
                await asyncio.sleep(0.05)
            assert not ws.llama_swap_pending_yaml.exists()
            assert "ttl: 1234" in ws.llama_swap_yaml.read_text(encoding="utf-8")

            # 4. Verify fault isolation: restarting chassis daemon NEVER interrupts active llama-swap stream!
            stream_task2 = asyncio.create_task(_long_stream())
            await asyncio.sleep(0.1)
            await app1.state.chassis.shutdown()

            # Sibling router PID MUST still be running and finish streaming cleanly!
            assert lifecycle.status().running is True
            assert lifecycle.status().pid == router_pid
            stream_lines2 = await stream_task2
            assert stream_lines2[-1] == "data: [DONE]"

            # Boot Daemon #2 -> seamlessly re-attaches to same sibling llama-swap
            app2 = create_app(
                workspace=ws,
                nvml_backend=nvml,
                router_base_url=f"http://127.0.0.1:{router_port}",
                config_validator=validate_llama_swap_yaml,
                start_telemetry=False,
                start_router_sse=True,
            )
            await app2.state.chassis.startup(start_telemetry=False, start_router_sse=True)
            assert app2.state.chassis.router_lifecycle.status().pid == router_pid
            await app2.state.chassis.shutdown()
    finally:
        lifecycle.stop()


def test_control_plane_security_host_csrf_and_ws_stream(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    nvml = make_heterogeneous_dual_nvml()

    app = create_app(
        workspace=ws,
        nvml_backend=nvml,
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # Valid localhost request succeeds
        ok_resp = client.get("/api/v1/health")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["status"] == "ok"

        # Non-localhost Host header (DNS rebinding) MUST return 403
        bad_host = client.get("/api/v1/health", headers={"Host": "evil.attacker.example:8420"})
        assert bad_host.status_code == 403

        # Cross-origin mutating request (CSRF) MUST return 403
        bad_origin = client.post(
            "/api/v1/hardware/rescan",
            headers={"Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403

        # Same-origin localhost mutating request succeeds
        good_origin = client.post(
            "/api/v1/hardware/rescan",
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert good_origin.status_code == 200
        assert len(good_origin.json()["hardware"]["gpus"]) == 2

        # Cross-origin WebSocket upgrade MUST be rejected
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "127.0.0.1:8420", "Origin": "https://evil.example"},
        ):
            pass

        # Multiplexed WS /api/v1/stream sends initial state frame on valid localhost origin
        with client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "127.0.0.1:8420", "Origin": "http://127.0.0.1:8420"},
        ) as ws_conn:
            hello = json.loads(ws_conn.receive_text())
            assert hello["type"] == "hello"
            assert "router" in hello
