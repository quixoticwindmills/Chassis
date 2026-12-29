"""Unit tests for worker supervisor env hardening, launch assets, Windows prototypes, and ephemeral spawning."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from chassis.cli.worker_cmds import register_worker_commands
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    LoadedLora,
    ModelArtifact,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
)
from chassis.core.workspace import Workspace
from chassis.engines.base import LaunchSpec
from chassis.library.artifacts import inspect_gguf_artifact
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.worker.containment_windows import WindowsContainmentHandle, spawn_windows_contained
from chassis.worker.supervisor import (
    WorkerSpecFile,
    build_worker_env,
    resolve_config_launch_assets,
    spawn_ephemeral_worker,
)
from tests.fakes.gguf_builder import write_synthetic_gguf

FAKE_ENGINE_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_engine_server.py"


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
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
        host_memory=HostMemoryInfo(
            ram_total_mib=65536,
            ram_usable_mib=61440,
            ram_available_mib=50000,
        ),
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cpu_only_slot_sets_empty_cuda_visible_devices(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = RunConfig(
        config_id="cpu-slot",
        artifact_id="sha256:cpu",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[]),
    )
    env = build_worker_env(slot, _hw(), ws, LaunchSpec(argv=["true"]))
    assert env["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize(
    "protected_key",
    ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "PATH", "HOME", "TMPDIR", "CHASSIS_HOME"],
)
def test_extra_env_cannot_clobber_protected_keys(tmp_path: Path, protected_key: str) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    slot = RunConfig(
        config_id="prot-slot",
        artifact_id="sha256:prot",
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
        runtime=ConfigRuntime(extra_env={protected_key: "tampered"}),
    )
    with pytest.raises(ValueError, match="Protected worker environment variable"):
        build_worker_env(slot, _hw(), ws, LaunchSpec(argv=["true"]))


def test_tokenizers_parallelism_allowed_and_secret_keys_rejected(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    good_slot = RunConfig(
        config_id="tok-slot",
        artifact_id="sha256:tok",
        engine_component="llama.cpp:baseline",
        runtime=ConfigRuntime(extra_env={"TOKENIZERS_PARALLELISM": "false"}),
    )
    env = build_worker_env(good_slot, _hw(), ws, LaunchSpec(argv=["true"]))
    assert env["TOKENIZERS_PARALLELISM"] == "false"

    for bad_key in ("HF_TOKEN", "SESSION_COOKIE", "MY_API_KEY_V2", "DB_PASS_HASH"):
        bad_slot = RunConfig(
            config_id="bad-slot",
            artifact_id="sha256:bad",
            engine_component="llama.cpp:baseline",
            runtime=ConfigRuntime(extra_env={bad_key: "secret-value"}),
        )
        with pytest.raises(ValueError, match="Disallowed worker environment variable"):
            build_worker_env(bad_slot, _hw(), ws, LaunchSpec(argv=["true"]))


def test_missing_lora_raises_file_not_found(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    tpl_reg = ChatTemplateRegistry(ws)
    lora_reg = LoraRegistry(ws)

    gguf = write_synthetic_gguf(tmp_path / "base.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)

    slot = RunConfig(
        config_id="lora-missing",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        runtime=ConfigRuntime(
            loaded_loras=[LoadedLora(id=0, lora_id="does-not-exist", scale=1.0)]
        ),
    )
    with pytest.raises(FileNotFoundError, match="does-not-exist"):
        resolve_config_launch_assets(
            slot,
            artifact,
            config_store=store,
            template_registry=tpl_reg,
            lora_registry=lora_reg,
        )


def test_resolve_slot_launch_assets_finds_existing_lora(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    lora_file = ws.loras_dir / "adapter-a.gguf"
    lora_file.write_bytes(b"GGUF_LORA")
    artifact = ModelArtifact(
        artifact_id="sha256:123",
        name="model.gguf",
        format="gguf",
        path=str(tmp_path / "model.gguf"),
        filename="model.gguf",
        size_bytes=123,
        sha256="123",
    )
    slot = RunConfig(
        config_id="lora-ok",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        runtime=ConfigRuntime(
            loaded_loras=[LoadedLora(id=2, lora_id="adapter-a", scale=0.5)]
        ),
    )
    tpl, loras, mmproj = resolve_config_launch_assets(
        slot,
        artifact,
        config_store=store,
        template_registry=ChatTemplateRegistry(ws),
        lora_registry=LoraRegistry(ws),
    )
    assert tpl is None
    assert loras == {2: lora_file}
    assert mmproj is None


def test_containment_windows_declares_all_kernel32_prototypes() -> None:
    win_py = Path(__file__).resolve().parents[2] / "src" / "chassis" / "worker" / "containment_windows.py"
    source = win_py.read_text(encoding="utf-8")

    assert 'WinDLL("kernel32", use_last_error=True)' in source
    assert "ctypes.get_last_error()" in source
    assert "DETACHED_PROCESS" not in source
    assert "CREATE_NO_WINDOW" in source

    required_symbols = (
        "CreateJobObjectW",
        "SetInformationJobObject",
        "QueryInformationJobObject",
        "AssignProcessToJobObject",
        "CreateEventW",
        "OpenEventW",
        "SetEvent",
        "WaitForSingleObject",
        "ResumeThread",
        "CloseHandle",
        "TerminateJobObject",
    )
    for sym in required_symbols:
        assert re.search(rf"k32\.{sym}\.argtypes\s*=", source), f"Missing argtypes for {sym}"
        assert re.search(rf"k32\.{sym}\.restype\s*=", source), f"Missing restype for {sym}"


def test_windows_handle_close_joins_watch_thread_and_zeros_handles() -> None:
    closed: list[int] = []

    class _Backend:
        def wait_event(self, _h: int, _ms: int) -> bool:
            time.sleep(0.05)
            return False

        def close_handle(self, h: int) -> None:
            closed.append(h)

    proc = SimpleNamespace(pid=1234, poll=lambda: 0)
    handle = WindowsContainmentHandle(
        process=proc,  # type: ignore[arg-type]
        job_handle=111,
        stop_event_handle=222,
        event_name="Local\\Test",
        backend=_Backend(),
    )
    stop_flag = threading.Event()
    t = handle.start_stop_listener(lambda: None, stop_flag)
    assert t.is_alive()
    handle.close()
    assert not t.is_alive()
    assert handle._job is None
    assert handle._event is None
    assert handle.job_handle == 0
    assert handle.stop_event_handle == 0
    assert closed == [222, 111]


def test_windows_assign_failure_terminates_process() -> None:
    terminated: list[bool] = []

    class _FailingAssignBackend:
        def create_kill_on_close_job(self) -> int:
            return 10

        def create_event(self, _name: str) -> int:
            return 20

        def assign_process(self, _j: int, _p: int) -> None:
            raise OSError("assign failed")

        def close_handle(self, _h: int) -> None:
            pass

    class _FakeProc:
        pid = 999
        _handle = 888

        def terminate(self) -> None:
            terminated.append(True)

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return -1

    with (
        patch("chassis.worker.containment_windows.subprocess.Popen", return_value=_FakeProc()),
        pytest.raises(OSError, match="assign failed"),
    ):
        spawn_windows_contained(
            ["true"],
            env={},
            config_id="s1",
            port=8080,
            win32_backend=_FailingAssignBackend(),
        )
    assert terminated == [True]


def test_worker_stop_cmd_is_idempotent_on_missing_event() -> None:
    import typer

    app = typer.Typer()
    register_worker_commands(app)
    runner = CliRunner()
    with patch(
        "chassis.cli.worker_cmds.signal_windows_worker_stop",
        side_effect=FileNotFoundError("event not found"),
    ):
        res = runner.invoke(app, ["_worker-stop", "--config", "gone", "--port", "9999"])
    assert res.exit_code == 0


@pytest.mark.asyncio
async def test_spawn_ephemeral_worker_lifecycle(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_script = bin_dir / "fake_engine_server.py"
    fake_script.write_bytes(FAKE_ENGINE_SCRIPT.read_bytes())
    wrapper = bin_dir / "fake-llama-server"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"sys.argv[0] = {str(fake_script)!r}\n"
        f"runpy.run_path({str(fake_script)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    gguf = write_synthetic_gguf(tmp_path / "eph.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    slot = RunConfig(
        config_id="eph-slot",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        sandbox_profile="direct",
    )
    spec = WorkerSpecFile(
        config=slot,
        artifact=artifact,
        binary_path=str(wrapper),
        prefer_systemd=False,
    )
    port = _free_port()

    proc_ref = None
    async with spawn_ephemeral_worker(spec, port=port, chassis_home=tmp_path / "ws", grace_s=3.0) as proc:
        proc_ref = proc
        deadline = time.monotonic() + 10.0
        healthy = False
        async with httpx.AsyncClient(timeout=1.0) as client:
            while time.monotonic() < deadline:
                try:
                    resp = await client.get(f"http://127.0.0.1:{port}/health")
                    if resp.status_code == 200:
                        healthy = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.05)
        assert healthy, "Ephemeral worker did not become healthy"

    assert proc_ref is not None
    assert proc_ref.returncode is not None
    if os.name == "posix":
        assert proc_ref.returncode == 0
