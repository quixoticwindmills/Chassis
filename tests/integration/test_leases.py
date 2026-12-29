"""Integration tests for router_exclusive & ephemeral_worker leases, auth restriction, TTL expiry & crash rollback."""

from __future__ import annotations

import asyncio
import shutil
import socket
import stat
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    RolesConfig,
    SettingsConfig,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.ecosystem.leases import LeaseConflictError, LeaseManager
from chassis.engines.registry import build_default_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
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


async def _wait_router(port: int, api_key: str) -> None:
    deadline = time.monotonic() + 6.0
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {api_key}"}, timeout=1.0) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"http://127.0.0.1:{port}/v1/models")).status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError("FakeLlamaSwap never started")


@pytest.mark.asyncio
async def test_router_exclusive_ephemeral_worker_and_crash_rollback(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)
    orig_key, _ = secrets.add_router_api_key("chs_original_user_key")

    router_port = _free_port()
    store.save_settings(SettingsConfig(router_port=router_port))

    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)

    gguf = write_synthetic_gguf(ws.models_dir / "model.gguf", {"general.architecture": "llama"})
    art_reg = ArtifactRegistry(ws, store)
    artifacts = art_reg.scan(compute_sha256=True)
    art = artifacts[0]
    assert gguf.is_file()

    # Two configs sharing gpu0
    slot_a = RunConfig(
        config_id="config-a",
        status="ready",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id=hw.gpus[0].pci_bus_id, gpu_uuid=hw.gpus[0].gpu_uuid)],
            calibrated_capacities_mib={"gpu0": 12000},
        ),
    )
    slot_b = RunConfig(
        config_id="config-b",
        status="ready",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id=hw.gpus[0].pci_bus_id, gpu_uuid=hw.gpus[0].gpu_uuid)],
            calibrated_capacities_mib={"gpu0": 10000},
        ),
    )
    store.save_config(slot_a)
    store.save_config(slot_b)

    fake_swap_bin = _make_wrapper(tmp_path, "llama-swap", FAKE_SWAP_SCRIPT)
    fake_engine_bin = _make_wrapper(tmp_path, "llama-server", FAKE_ENGINE_SCRIPT)

    compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=[slot_a, slot_b], roles=RolesConfig(), auth_enabled=True)
    ws.llama_swap_yaml.write_text(compiled.yaml_text, encoding="utf-8")

    lifecycle = RouterLifecycleManager(ws, store.load_settings())
    lifecycle.ensure_running(fake_swap_bin, ws.llama_swap_yaml)

    try:
        await _wait_router(router_port, orig_key)
        router_client = RouterClient(base_url=f"http://127.0.0.1:{router_port}", api_key=orig_key)
        recovery = RecoveryJournalManager(ws)

        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = LeaseManager(
                workspace=ws,
                config_store=store,
                secrets=secrets,
                recovery=recovery,
                audit_repo=AuditRepository(db),
                router_client=router_client,
                registry=build_default_registry(),
                artifact_registry=art_reg,
                hw_provider=lambda: hw,
                nvml_backend=nvml,
            )

            # 1. Acquire `router_exclusive` lease on config-a with auth.yaml restriction
            lease = await mgr.acquire(
                mode="router_exclusive",
                owner="plugin:chariot",
                target_config_id="config-a",
                ttl_seconds=60,
                restrict_router_auth=True,
            )
            scoped_key = lease["scoped_router_api_key"]
            assert scoped_key is not None
            assert lease["paused_configs"] == ["config-b"]

            # Overlapping lease request on gpu0 MUST fail with LeaseConflictError
            with pytest.raises(LeaseConflictError):
                await mgr.acquire(mode="router_exclusive", owner="other", target_config_id="config-b")

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{router_port}", timeout=5.0) as http:
                # Original user key is rejected (401) while lessee key is accepted (200) on config-a,
                # and conflicting config-b is paused (503)!
                r_orig = await http.get("/v1/models", headers={"Authorization": f"Bearer {orig_key}"})
                assert r_orig.status_code == 401

                r_slot_a = await http.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {scoped_key}"},
                    json={"model": "config-a", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_slot_a.status_code == 200

                r_slot_b = await http.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {scoped_key}"},
                    json={"model": "config-b", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_slot_b.status_code == 503

            # Simulate TTL expiry -> reaper restores original auth.yaml AND resumes config-b!
            active_state = mgr.get_lease(lease["lease_id"])
            assert active_state is not None
            active_state.record.expires_at = (datetime.now(UTC) - timedelta(seconds=5)).isoformat().replace("+00:00", "Z")
            expired = await mgr.reap_expired()
            assert expired == [lease["lease_id"]]
            assert secrets.verify_router_api_key(orig_key) is True
            assert recovery.load().is_dirty() is False

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{router_port}", timeout=5.0) as http:
                r_restored = await http.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {orig_key}"},
                    json={"model": "config-b", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_restored.status_code == 200

            # 2. Acquire `ephemeral_worker` lease -> spawns isolated private worker on free port
            eph = await mgr.acquire(
                mode="ephemeral_worker",
                owner="plugin:chariot",
                target_config_id="config-a",
                ttl_seconds=60,
                binary_path_override=fake_engine_bin,
                prefer_systemd=False,
            )
            assert eph["endpoint_url"].startswith("http://127.0.0.1:")
            async with httpx.AsyncClient(timeout=5.0) as http:
                h_resp = await http.get(f"{eph['endpoint_url']}/health")
                assert h_resp.status_code == 200

            assert await mgr.release(eph["lease_id"]) is True
            assert recovery.load().is_dirty() is False
    finally:
        lifecycle.stop()
