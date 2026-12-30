"""Phase 2 unit tests: ACLs, admin/daemon tokens, nonced stop events, sandbox, probes, power verify."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from typer.testing import CliRunner

from chassis.bench.probes import ProbeStepMeasurement, run_max_context_probe
from chassis.cli.main import power_app
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    RolesConfig,
    RunConfig,
    SettingsConfig,
)
from chassis.core.secrets import SecretsStore, apply_owner_only_acl, hash_api_key
from chassis.core.workspace import Workspace
from chassis.hardware.power import DEFAULT_LINUX_HELPER_PATH, verify_priv_helper
from chassis.router.client import RouterClient
from chassis.router.compiler import compile_llama_swap_config
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.worker.containment_windows import stop_event_name
from chassis.worker.sandbox_linux import build_bwrap_argv


def _ws(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    return ws


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        gpus=[GpuInfo(index=0, pool="gpu0", name="RTX 3090", gpu_uuid="GPU-0",
                      pci_bus_id="0000:01:00.0", sm_major=8, sm_minor=6, sm_arch="sm_86",
                      vram_total_mib=24576, vram_usable_mib=23552)],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def _slot(parallel: int = 1) -> RunConfig:
    return RunConfig(
        config_id="slot-a", status="ready", artifact_id="sha256:abc",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-0")],
                                calibrated_capacities_mib={"gpu0": 12000}),
        runtime=ConfigRuntime(parallel=parallel),
    )


# --- 2.1 admin token -------------------------------------------------------

def test_admin_token_always_retained_in_auth_yaml(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    secrets = SecretsStore(ws)
    admin = secrets.ensure_router_admin_token("chs_admin_fixed")
    secrets.add_router_api_key("chs_user_key")
    assert hash_api_key(admin) in secrets.load_auth_keys()
    # Lease-style rewrite with only a scoped key must retain admin.
    secrets.write_auth_keys([hash_api_key("chs_scoped")])
    keys = secrets.load_auth_keys()
    assert hash_api_key(admin) in keys and hash_api_key("chs_scoped") in keys
    assert secrets.verify_router_api_key(admin)


def test_router_client_sends_admin_bearer(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    secrets = SecretsStore(ws)
    secrets.ensure_router_admin_token("chs_admin_xyz")
    client = RouterClient(base_url="http://127.0.0.1:8080", api_key="chs_user")
    client.admin_token_provider = lambda: secrets.get_router_admin_token()
    assert client._headers() == {"Authorization": "Bearer chs_admin_xyz"}
    client.admin_token_provider = None
    assert client._headers() == {"Authorization": "Bearer chs_user"}


# --- 2.2 ACLs ---------------------------------------------------------------

def test_apply_owner_only_acl_posix_modes(tmp_path: Path) -> None:
    f = tmp_path / "secrets.env"
    f.write_text("x=1")
    f.chmod(0o644)
    d = tmp_path / "db"
    d.mkdir()
    apply_owner_only_acl(f)
    apply_owner_only_acl(d)
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert stat.S_IMODE(d.stat().st_mode) == 0o700


def test_apply_owner_only_acl_windows_icacls(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    f = tmp_path / "auth.yaml"
    f.write_text("keys: []")
    d = tmp_path / "db"
    d.mkdir()
    apply_owner_only_acl(f, os_name="nt", run=fake_run, user="Alice")
    apply_owner_only_acl(d, os_name="nt", run=fake_run, user="Alice")
    assert calls == [
        ["icacls", str(f), "/inheritance:r", "/grant:r", "Alice:(R,W)"],
        ["icacls", str(d), "/inheritance:r", "/grant:r", "Alice:(OI)(CI)F"],
    ]


# --- 2.2 nonced stop events + compiler parity -------------------------------

def test_stop_event_name_nonce(tmp_path: Path) -> None:
    assert stop_event_name("slot-a", 8080) == r"Local\ChassisWorkerStop_slot-a_8080"
    assert stop_event_name("slot-a", 8080, nonce="Ab12Cd34") == r"Local\ChassisWorkerStop_slot-a_8080_ab12cd34"
    with pytest.raises(ValueError):
        stop_event_name("slot-a", 8080, nonce="xyz")


def test_compiler_windows_cmd_and_cmdstop_share_nonce(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    compiled = compile_llama_swap_config(
        workspace=ws, hw=_hw(), configs=[_slot()], roles=RolesConfig(),
        target_os="nt", worker_nonces={"slot-a": "deadbeef"},
    )
    entry = yaml.safe_load(compiled.yaml_text)["models"]["slot-a"]
    assert "--nonce deadbeef" in entry["cmd"] and "--nonce deadbeef" in entry["cmdStop"]
    assert "_worker " in entry["cmd"] and "_worker-stop" in entry["cmdStop"]
    # POSIX: no nonce on either.
    compiled_posix = compile_llama_swap_config(
        workspace=ws, hw=_hw(), configs=[_slot()], roles=RolesConfig(), target_os="posix")
    posix_entry = yaml.safe_load(compiled_posix.yaml_text)["models"]["slot-a"]
    assert "--nonce" not in posix_entry["cmd"] and "cmdStop" not in posix_entry


def test_windows_task_scheduler_success_and_fallback(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    mgr = RouterLifecycleManager(ws)
    seen: list[list[str]] = []

    def ok(argv, **kw):
        seen.append(argv)
        if "/Query" in argv:
            return SimpleNamespace(returncode=0, stdout="Status: Running\n")
        return SimpleNamespace(returncode=0, stdout="")

    mgr.task_runner = ok

    with patch.object(shutil, "which", return_value="/usr/bin/schtasks"):
        assert mgr.try_windows_task(Path("llama-swap.exe"), ws.llama_swap_yaml, "127.0.0.1:8080") is True
    assert seen[0][:3] == ["schtasks", "/Create", "/TN"]
    assert "/ST" not in seen[0]
    assert seen[1] == ["schtasks", "/Run", "/TN", "ChassisLlamaSwap"]

    # status() queries the task and stop() invokes /End
    mgr.pid_file.parent.mkdir(parents=True, exist_ok=True)
    mgr.pid_file.write_text(json.dumps({"pid": 0, "mode": "windows_task_scheduler", "listen_addr": "127.0.0.1:8080"}))
    assert mgr.status().running is True
    assert mgr.stop() is True
    assert ["schtasks", "/End", "/TN", "ChassisLlamaSwap"] in seen
    assert not mgr.pid_file.exists()

    with patch.object(shutil, "which", return_value=None):
        assert mgr.try_windows_task(Path("llama-swap.exe"), ws.llama_swap_yaml, "127.0.0.1:8080") is False
    with patch.object(shutil, "which", return_value="/usr/bin/schtasks"), \
         patch.object(mgr, "_run_task_cmd", lambda a: SimpleNamespace(returncode=1)):
        assert mgr.try_windows_task(Path("llama-swap.exe"), ws.llama_swap_yaml, "127.0.0.1:8080") is False


# --- 2.3 sandbox -------------------------------------------------------------

def test_bwrap_pci_and_cuda_cache_tmpfs_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig = shutil.which
    monkeypatch.setattr(shutil, "which", lambda c: "/usr/bin/bwrap" if c == "bwrap" else orig(c))
    ws = _ws(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()
    argv = build_bwrap_argv(engine_argv=["/bin/true"], inner_port=18080, sock_dir=sock_dir,
                            workspace=ws, ro_bind_paths=[])
    if Path("/sys/bus/pci").exists():
        idx = argv.index("/sys/bus/pci")
        assert argv[idx - 1: idx + 1] == ["--ro-bind", "/sys/bus/pci"]
    tmp_idx = argv.index("/tmp")
    cuda_idx = argv.index("/tmp/cuda-cache")
    assert argv[tmp_idx - 1] == "--tmpfs" and argv[cuda_idx - 1] == "--tmpfs" and tmp_idx < cuda_idx
    assert argv[cuda_idx + 1:cuda_idx + 3] == ["--setenv", "CUDA_CACHE_PATH"]
    assert argv[cuda_idx + 3] == "/tmp/cuda-cache"


# --- 2.4 probes + power verify ------------------------------------------------

@pytest.mark.asyncio
async def test_probe_dynamic_kv_drives_parallel_concurrency() -> None:
    slot = _slot(parallel=4)
    artifact = ModelArtifact(artifact_id="sha256:abc", name="m", path="/tmp/m.gguf",
                             format="gguf", size_bytes=1, n_ctx_train=8192)
    fills: list[int] = []

    async def fill(n_ctx: int) -> None:
        fills.append(n_ctx)

    async def evaluator(n_ctx: int) -> ProbeStepMeasurement:
        return ProbeStepMeasurement(n_ctx=n_ctx, succeeded=True, peak_vram_by_pool={"gpu0": 1000})

    result = await run_max_context_probe(config=slot, artifact=artifact, hw=_hw(),
                                         evaluator=evaluator, dynamic_kv_allocation=True,
                                         concurrent_fill=fill)
    assert result.concurrency == 4
    assert fills and len(fills) % 4 == 0

    fills.clear()
    result2 = await run_max_context_probe(config=_slot(parallel=4), artifact=artifact, hw=_hw(),
                                          evaluator=evaluator, dynamic_kv_allocation=False,
                                          concurrent_fill=fill)
    assert result2.concurrency == 1 and fills == []


def test_power_verify_versioned_helper_sha256(tmp_path: Path) -> None:
    helper = tmp_path / "priv-helper-v1"
    helper.write_bytes(b"#!/bin/sh\ntrue\n")
    digest = hashlib.sha256(helper.read_bytes()).hexdigest()
    report = verify_priv_helper(helper, expected_sha256=digest)
    assert report["ok"] is True and report["sha256"] == digest
    assert report["path"] == str(helper)
    assert Path("/usr/local/libexec/chassis/priv-helper-v1") == DEFAULT_LINUX_HELPER_PATH
    mismatch = verify_priv_helper(helper, expected_sha256="0" * 64)
    assert mismatch["ok"] is False
    assert any("0440" in step for step in mismatch["remediation"])
    assert any("mkdir -p" in step for step in mismatch["remediation"])

    runner = CliRunner()
    res = runner.invoke(power_app, ["verify", "--json", "--helper-path", str(helper)])
    # CLI compares against bundled helper; only assert JSON shape + path.
    assert res.exit_code in (0, 1)
    payload = json.loads(res.stdout)
    assert payload["path"] == str(helper) and payload["sha256"] == digest
    assert set(payload) >= {"installed", "sha256", "expected_sha256", "ok", "remediation"}
    assert SettingsConfig().require_local_auth is False
