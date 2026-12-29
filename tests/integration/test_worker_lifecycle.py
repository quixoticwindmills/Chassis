"""Integration tests for worker supervisor lifecycle, env allowlist, bwrap UDS bridge, Windows JobObj, and NVML barrier."""

from __future__ import annotations

import asyncio
import shutil
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.artifacts import inspect_gguf_artifact
from chassis.worker.containment_windows import (
    signal_windows_worker_stop,
    stop_event_name,
)
from chassis.worker.supervisor import build_worker_env, run_supervised_worker
from tests.fakes.fake_nvml import FakeRunningProcess, make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

FAKE_ENGINE_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_engine_server.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_executable_fake_binary(tmp_path: Path) -> Path:
    """Create a self-contained executable fake engine inside bin/ (mirrors data/bin/pkg)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bundled_script = bin_dir / "fake_engine_server.py"
    shutil.copy2(FAKE_ENGINE_SCRIPT, bundled_script)
    wrapper = bin_dir / "fake-llama-server"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"sys.argv[0] = {str(bundled_script)!r}\n"
        f"runpy.run_path({str(bundled_script)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def _test_hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        cuda_version="13.0",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                pci_bus_id="0000:01:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ],
        p2p_ready=False,
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=61440, ram_available_mib=50000
        ),
    )


async def _wait_for_health(port: int, timeout_s: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=1.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"http://127.0.0.1:{port}/health")
                if resp.status_code == 200:
                    return resp.json()
            except Exception:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError(f"Worker on port {port} never became healthy within {timeout_s}s")


def test_worker_env_allowlist_blocks_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret")
    monkeypatch.setenv("CHASSIS_ADMIN_TOKEN", "admin_secret")
    monkeypatch.setenv("MY_CUSTOM_HOST_SECRET", "do_not_leak")

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _test_hw()
    config = RunConfig(
        config_id="env-test",
        artifact_id="sha256:123",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id="0000:01:00.0",
                    gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                )
            ]
        ),
        runtime=ConfigRuntime(extra_env={"GGML_CUDA_GRAPHS": "1"}),
    )

    from chassis.engines.base import LaunchSpec

    env = build_worker_env(config, hw, ws, LaunchSpec(argv=["true"]))
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-11111111-2222-3333-4444-555555555555"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["GGML_CUDA_GRAPHS"] == "1"
    assert "HF_TOKEN" not in env
    assert "CHASSIS_ADMIN_TOKEN" not in env
    assert "MY_CUSTOM_HOST_SECRET" not in env

    # Integer CUDA mask fallback resolves validated ordinal index
    env_int = build_worker_env(
        config, hw, ws, LaunchSpec(argv=["true"]), requires_integer_cuda_mask=True
    )
    assert env_int["CUDA_VISIBLE_DEVICES"] == "0"

    # Attempting to sneak a secret via config.runtime.extra_env must fail
    config.runtime.extra_env["LD_PRELOAD"] = "/tmp/evil.so"
    with pytest.raises(ValueError, match="Disallowed worker environment variable"):
        build_worker_env(config, hw, ws, LaunchSpec(argv=["true"]))


@pytest.mark.asyncio
async def test_direct_worker_lifecycle_sse_and_nvml_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_should_never_appear_in_worker")

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _test_hw()
    nvml = make_single_3090_nvml()

    gguf = write_synthetic_gguf(tmp_path / "m.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    fake_bin = _make_executable_fake_binary(tmp_path)
    port = _free_port()

    config = RunConfig(
        config_id="direct-config",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        sandbox_profile="direct",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id="0000:01:00.0",
                    gpu_uuid=hw.gpus[0].gpu_uuid,
                )
            ]
        ),
    )

    stop_event = asyncio.Event()
    engine_pid_box: list[int] = []

    def _on_started(handle) -> None:
        engine_pid_box.append(handle.pid)
        # Register the running worker PID on FakeNVML GPU 0 to test the VRAM release barrier!
        nvml.gpus[0].compute_procs.append(FakeRunningProcess(pid=handle.pid, usedGpuMemory=8_000_000_000))

    worker_task = asyncio.create_task(
        run_supervised_worker(
            workspace=ws,
            config=config,
            artifact=artifact,
            adapter=build_registry().get("llama.cpp:baseline"),
            binary_path=fake_bin,
            port=port,
            hw=hw,
            prefer_systemd=False,
            nvml_timeout_s=3.0,
            nvml_backend=nvml,
            external_stop_event=stop_event,
            on_started=_on_started,
        )
    )

    health = await _wait_for_health(port)
    assert health["status"] == "ok"

    async with httpx.AsyncClient(timeout=5.0) as client:
        # 1. Verify zero secret leakage in live child env
        env_resp = (await client.get(f"http://127.0.0.1:{port}/debug/env")).json()
        assert "HF_TOKEN" not in env_resp["env"]
        assert env_resp["env"]["CUDA_VISIBLE_DEVICES"] == hw.gpus[0].gpu_uuid

        # 2. Verify OpenAI SSE stream
        chunks: list[str] = []
        async with client.stream(
            "POST",
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={"model": "test", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    chunks.append(line)
        assert any("streamed" in c for c in chunks)
        assert chunks[-1] == "data: [DONE]"

    # 3. Trigger graceful teardown; clear FakeNVML compute_procs 200ms later so barrier MUST wait!
    def _delayed_vram_release() -> None:
        time.sleep(0.25)
        nvml.gpus[0].compute_procs.clear()

    releaser = threading.Thread(target=_delayed_vram_release, daemon=True)
    releaser.start()
    stop_event.set()

    result = await worker_task
    releaser.join(timeout=2.0)

    assert result.exit_code == 0
    assert result.containment_mode == "setsid_pdeathsig"
    assert result.run_dir_cleaned is True
    assert result.nvml_result is not None
    assert result.nvml_result.released is True
    assert result.nvml_result.timed_out is False
    assert result.nvml_result.elapsed_s >= 0.15
    assert engine_pid_box[0] in result.snapshotted_pids


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap (bwrap) not installed")
@pytest.mark.asyncio
async def test_linux_bwrap_unshare_net_isolation_and_uds_sse_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_top_secret_token")

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)
    secrets.set_secret("HF_TOKEN", "hf_super_secret_file")

    # Create a sentinel file in real $HOME? Avoid touching real $HOME — verify config/secrets.env
    # and also check that $HOME appears empty inside sandbox!
    hw = _test_hw()
    nvml = make_single_3090_nvml()
    gguf = write_synthetic_gguf(tmp_path / "sandboxed.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    fake_bin = _make_executable_fake_binary(tmp_path)
    port = _free_port()

    config = RunConfig(
        config_id="bwrap-config",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        sandbox_profile="linux_bwrap_offline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id="0000:01:00.0",
                    gpu_uuid=hw.gpus[0].gpu_uuid,
                )
            ]
        ),
    )

    # Start a host-side TCP listener on another loopback port to prove sandbox cannot reach host loopback
    host_probe_port = _free_port()
    host_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    host_sock.bind(("127.0.0.1", host_probe_port))
    host_sock.listen(1)

    stop_event = asyncio.Event()
    worker_task = asyncio.create_task(
        run_supervised_worker(
            workspace=ws,
            config=config,
            artifact=artifact,
            adapter=build_registry().get("llama.cpp:baseline"),
            binary_path=fake_bin,
            port=port,
            hw=hw,
            prefer_systemd=False,
            nvml_timeout_s=3.0,
            nvml_backend=nvml,
            external_stop_event=stop_event,
        )
    )

    try:
        health = await _wait_for_health(port, timeout_s=10.0)
        assert health["status"] == "ok"

        async with httpx.AsyncClient(timeout=5.0) as client:
            # 1. Outbound internet egress MUST fail with ENETUNREACH inside --unshare-net
            ext_egress = (
                await client.get(f"http://127.0.0.1:{port}/debug/egress", params={"host": "1.1.1.1", "port": 80})
            ).json()
            assert ext_egress["connected"] is False
            assert ext_egress["errno"] in {"ENETUNREACH", "EHOSTUNREACH", "EACCES", "ECONNREFUSED"}

            # 2. Host loopback outside the UDS bridge MUST be unreachable (isolated netns)
            host_egress = (
                await client.get(
                    f"http://127.0.0.1:{port}/debug/egress",
                    params={"host": "127.0.0.1", "port": host_probe_port},
                )
            ).json()
            assert host_egress["connected"] is False

            # 3. config/secrets.env MUST NOT be readable inside bwrap
            fs_resp = (
                await client.get(
                    f"http://127.0.0.1:{port}/debug/fs",
                    params={"path": str(ws.secrets_env)},
                )
            ).json()
            assert fs_resp["readable"] is False

            # 4. Zero host secrets in env
            env_resp = (await client.get(f"http://127.0.0.1:{port}/debug/env")).json()
            assert "HF_TOKEN" not in env_resp["env"]

            # 5. Zero-buffer SSE streaming across host TCP <-> UDS <-> sandbox TCP works cleanly
            received_times: list[float] = []
            lines: list[str] = []
            async with client.stream(
                "POST",
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={"model": "test", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        received_times.append(time.monotonic())
                        lines.append(line)
            assert any("streamed" in line for line in lines)
            assert lines[-1] == "data: [DONE]"
            # Chunks arrive incrementally (~0.02s apart in fake server), not buffered until EOF
            assert len(received_times) >= 5
            assert (received_times[-1] - received_times[0]) >= 0.04
    finally:
        host_sock.close()
        stop_event.set()

    result = await worker_task
    assert result.exit_code == 0
    assert result.run_dir_cleaned is True
    assert result.nvml_result is not None
    assert result.nvml_result.released is True


class _FakeWin32Backend:
    """In-memory Win32 Job Object + Named Event backend for testing Windows stop contract on any OS."""

    def __init__(self) -> None:
        self._next_handle = 100
        self.jobs: dict[int, set[int]] = {}
        self.terminated_jobs: list[int] = []
        self.events_by_name: dict[str, threading.Event] = {}
        self.events_by_handle: dict[int, threading.Event] = {}

    def create_kill_on_close_job(self) -> int:
        h = self._next_handle
        self._next_handle += 1
        self.jobs[h] = set()
        return h

    def assign_process(self, job_handle: int, process_handle: int) -> None:
        self.jobs[job_handle].add(process_handle)

    def query_job_pids(self, job_handle: int) -> set[int]:
        return set(self.jobs.get(job_handle, set()))

    def terminate_job(self, job_handle: int, _exit_code: int = 0) -> None:
        self.terminated_jobs.append(job_handle)

    def create_event(self, name: str) -> int:
        h = self._next_handle
        self._next_handle += 1
        ev = threading.Event()
        self.events_by_name[name] = ev
        self.events_by_handle[h] = ev
        return h

    def open_event(self, name: str) -> int:
        if name not in self.events_by_name:
            raise OSError(f"Named event not found: {name}")
        h = self._next_handle
        self._next_handle += 1
        self.events_by_handle[h] = self.events_by_name[name]
        return h

    def set_event(self, event_handle: int) -> None:
        self.events_by_handle[event_handle].set()

    def wait_event(self, event_handle: int, timeout_ms: int) -> bool:
        return self.events_by_handle[event_handle].wait(timeout=timeout_ms / 1000.0)

    def close_handle(self, _handle: int) -> None:
        pass


@pytest.mark.asyncio
async def test_windows_job_object_and_named_event_stop_contract(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _test_hw()
    nvml = make_single_3090_nvml()
    win32 = _FakeWin32Backend()

    gguf = write_synthetic_gguf(tmp_path / "win.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    fake_bin = _make_executable_fake_binary(tmp_path)
    port = _free_port()

    config = RunConfig(
        config_id="win-config",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        sandbox_profile="direct",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id="0000:01:00.0",
                    gpu_uuid=hw.gpus[0].gpu_uuid,
                )
            ]
        ),
    )

    worker_task = asyncio.create_task(
        run_supervised_worker(
            workspace=ws,
            config=config,
            artifact=artifact,
            adapter=build_registry().get("llama.cpp:baseline"),
            binary_path=fake_bin,
            port=port,
            hw=hw,
            nvml_backend=nvml,
            win32_backend=win32,
        )
    )

    await _wait_for_health(port)
    assert stop_event_name("win-config", port) in win32.events_by_name

    # Simulate `chassis _worker-stop --config win-config --port <port>`
    assert signal_windows_worker_stop("win-config", port, win32_backend=win32) is True

    result = await worker_task
    assert result.exit_code == 0
    assert result.containment_mode == "windows_job_object"
    assert len(win32.terminated_jobs) == 1
    assert result.run_dir_cleaned is True
