from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from chassis.core.proc import is_pid_alive, terminate_process
from chassis.daemon.pidfile import health_check
from chassis.daemon.services import EngineInstallJobRegistry
from chassis.hardware.cuda_discovery import discover_cuda_lib_dirs
from chassis.hardware.probe import probe_hardware
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml


def _spawn_sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


def test_is_pid_alive_rejects_mismatched_start_time() -> None:
    proc = _spawn_sleeper()
    try:
        real = psutil.Process(proc.pid).create_time()
        assert is_pid_alive(proc.pid, expected_start_time=real)
        assert not is_pid_alive(proc.pid, expected_start_time=real + 100)
        assert not is_pid_alive(proc.pid, expected_start_time=real - 100)
    finally:
        proc.kill()
        proc.wait()


def test_terminate_process_rejects_mismatched_start_time_and_cmdline() -> None:
    proc = _spawn_sleeper()
    try:
        real = psutil.Process(proc.pid).create_time()
        assert not terminate_process(proc.pid, expected_start_time=real + 100, grace_s=0.2)
        assert proc.poll() is None
        assert not terminate_process(proc.pid, expected_start_time=real, expected_cmdline_tokens=("no-such-token",), grace_s=0.2)
        assert proc.poll() is None
        assert terminate_process(proc.pid, expected_start_time=real, expected_cmdline_tokens=(sys.executable.split("/")[-1],), grace_s=2.0)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_discover_cuda_lib_dirs_finds_home_cuda(tmp_path: Path, monkeypatch) -> None:
    lib = tmp_path / "cuda-13.0" / "lib64"
    lib.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Path.home() respects HOME on POSIX
    assert lib in discover_cuda_lib_dirs(home=tmp_path)


def test_probe_hardware_survives_single_gpu_handle_failure() -> None:
    nvml = make_heterogeneous_dual_nvml()
    orig = nvml.nvmlDeviceGetHandleByIndex
    def flaky(idx: int) -> int:
        if idx == 0:
            raise RuntimeError("boom")
        return orig(idx)
    nvml.nvmlDeviceGetHandleByIndex = flaky  # type: ignore[method-assign]
    hw = probe_hardware(nvml_backend=nvml)
    assert len(hw.gpus) == 1
    assert hw.gpus[0].name == "NVIDIA GeForce RTX 5090"


def test_engine_install_job_registry_caps_finished_jobs() -> None:
    reg = EngineInstallJobRegistry(max_completed=3)
    for i in range(6):
        reg.put({"job_id": f"j{i}", "status": "installed", "created_at": f"2026-01-01T00:00:0{i}Z"})
    assert len(reg.jobs) == 3
    assert set(reg.jobs) == {"j3", "j4", "j5"}
    reg.put({"job_id": "run", "status": "running", "created_at": "2026-01-01T00:01:00Z"})
    assert "run" in reg.jobs  # running jobs never pruned


def test_pidfile_health_check_ipv6_and_default_path(monkeypatch) -> None:
    seen: list[str] = []
    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def fake_urlopen(req, timeout=None):
        seen.append(req.full_url)
        return Resp()
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert health_check("::1", 8420)
    assert seen == ["http://[::1]:8420/api/v1/health"]


def test_spa_index_html_cache_control_no_cache(tmp_path: Path) -> None:
    from chassis.core.workspace import Workspace
    from chassis.daemon.app import create_app
    from tests.fakes.fake_nvml import make_single_3090_nvml
    dist = Path(__file__).resolve().parents[2] / "src" / "chassis" / "web" / "dist" / "index.html"
    if not dist.is_file():
        pytest.skip("Web SPA bundle not built")
    app = create_app(workspace=Workspace(tmp_path / "ws"), nvml_backend=make_single_3090_nvml(),
                     router_base_url="http://127.0.0.1:1", start_telemetry=False, start_router_sse=False)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-cache"


def test_is_pid_alive_large_starttime_ticks(monkeypatch) -> None:
    proc = _spawn_sleeper()
    try:
        monkeypatch.setattr("chassis.core.proc.read_proc_stat_fields", lambda pid: ("S", 2_000_000_000))
        assert is_pid_alive(proc.pid, expected_start_time=2_000_000_000)
        assert not is_pid_alive(proc.pid, expected_start_time=2_000_000_001)
    finally:
        proc.kill()
        proc.wait()


def test_engine_install_job_registry_prunes_done_warn_skipped() -> None:
    reg = EngineInstallJobRegistry(max_completed=2)
    for i, status in enumerate(["done", "warn", "skipped", "failed"]):
        reg.put({"job_id": f"j{i}", "status": status, "created_at": f"2026-01-01T00:00:0{i}Z"})
    assert len(reg.jobs) == 2
    assert set(reg.jobs) == {"j2", "j3"}
