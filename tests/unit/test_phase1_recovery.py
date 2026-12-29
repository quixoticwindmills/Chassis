"""Phase 1 Step 1.3: ephemeral worker journaling and crash-replay order."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from chassis.core.models import EphemeralWorkerRecord, LeaseRecord
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace


@pytest.mark.asyncio
async def test_ephemeral_worker_record_and_clear(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    mgr = RecoveryJournalManager(ws)
    mgr.record_ephemeral_worker("w1", pid=4242, pgid=4242, port=18080, gpu_uuids=["GPU-1"],
                                systemd_scope="chassis-w1.scope")
    mgr.record_ephemeral_worker(EphemeralWorkerRecord(worker_id="w2", pid=4343, port=18081))
    loaded = mgr.load()
    assert set(loaded.ephemeral_workers) == {"w1", "w2"}
    assert loaded.ephemeral_workers["w1"].systemd_scope == "chassis-w1.scope"
    assert loaded.is_dirty() is True
    mgr.clear_ephemeral_worker("w1")
    assert set(mgr.load().ephemeral_workers) == {"w2"}


@pytest.mark.asyncio
async def test_replay_reaps_ephemeral_workers_first(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    mgr = RecoveryJournalManager(ws)
    mgr.record_ephemeral_worker("w1", pid=4242, port=18080, gpu_uuids=["GPU-1"])
    mgr.record_power_baseline("0000:0a:00.0", 350)
    mgr.record_paused_configs(["slot-a"])
    mgr.record_lease(LeaseRecord(lease_id="lease-1", mode="router_exclusive", owner="x",
                                 expires_at="2026-12-21T12:00:00Z"))
    order: list[str] = []
    async def worker_cleaner(rec: EphemeralWorkerRecord) -> None: order.append(f"worker:{rec.worker_id}")
    async def power(pci: str, watts: int) -> None: order.append("power")
    async def auth(path: Path) -> None: order.append("auth")
    async def resume(configs: list[str]) -> None: order.append("resume")
    async def lease(lease: LeaseRecord) -> None: order.append("lease")
    report = await mgr.replay(power_restorer=power, router_resumer=resume, auth_restorer=auth,
                              lease_cleaner=lease, ephemeral_worker_cleaner=worker_cleaner)
    assert order == ["worker:w1", "power", "resume", "lease"]
    assert report.reaped_workers == ["w1"]
    assert mgr.load().is_dirty() is False


@pytest.mark.asyncio
async def test_replay_default_cleaner_terminates_real_process(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    mgr = RecoveryJournalManager(ws)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        mgr.record_ephemeral_worker("real", pid=proc.pid, port=18099)
        report = await mgr.replay()
        assert report.reaped_workers == ["real"]
        await asyncio.to_thread(proc.wait, timeout=10)
        assert proc.returncode is not None
        assert mgr.load().ephemeral_workers == {}
    finally:
        if proc.poll() is None:
            proc.kill()
