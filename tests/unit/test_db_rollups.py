"""Unit tests for SQLite WAL migrations, 1 Hz telemetry collection, 1m rollups, and VRAM drift."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import ConfigGpuBinding, ConfigPlacement, RunConfig, SettingsConfig
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.db.repos.telemetry_repo import (
    GpuTelemetrySample,
    HostTelemetrySample,
    TelemetryRepository,
)
from chassis.hardware.telemetry import TelemetryCollector, detect_vram_drift
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml


@pytest.mark.asyncio
async def test_db_wal_migrations_and_repositories(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "db" / "chassis.sqlite"
    async with Database(db_path) as db:
        applied_first = await db.migrate()
        assert applied_first == [1, 2, 3, 4]
        assert await db.journal_mode() == "wal"

        # Idempotent second migration call
        applied_second = await db.migrate()
        assert applied_second == []

        # Audit repo smoke
        audit = AuditRepository(db)
        event_id = await audit.record(
            category="drift",
            actor="daemon",
            action="hardware_drift_detected",
            target="gpu1",
            details={"reason": "driver_changed"},
        )
        assert event_id > 0
        events = await audit.list_events(category="drift")
        assert len(events) == 1
        assert events[0]["details"] == {"reason": "driver_changed"}

        # Benchmark repo smoke (foreign key + trial GPU metrics)
        bench = BenchmarkRepository(db)
        await bench.create_run(
            run_id="run-1",
            mode="target_ctx",
            profile_name="quick",
            artifact_sha256="a" * 64,
            config={"n_ctx": 32768},
        )
        await bench.create_trial(
            trial_id="trial-1",
            run_id="run-1",
            seq=1,
            engine_component="llama.cpp:baseline",
            engine_version="b5000",
            offload_strategy="vram_only",
            quality_shortcuts=[],
            n_ctx=32768,
            parallel=1,
            prompt_fill_tokens=16384,
            kv_quant_k="q8_0",
            kv_quant_v="q8_0",
        )
        await bench.upsert_trial_gpu_metrics(
            "trial-1",
            [
                {
                    "gpu_uuid": "GPU-1111",
                    "pci_bus_id": "00000000:0A:00.0",
                    "gpu_name": "RTX 5090",
                    "vram_total_mib": 32768,
                    "peak_vram_mib": 24100,
                    "start_temp_c": 42,
                    "peak_temp_c": 68,
                    "avg_power_w": 395.5,
                    "power_limit_w": 450.0,
                    "throttle_mask": 0,
                }
            ],
        )
        gpu_metrics = await bench.get_trial_gpu_metrics("trial-1")
        assert len(gpu_metrics) == 1
        assert gpu_metrics[0]["pci_bus_id"] == "0000:0a:00.0"
        assert gpu_metrics[0]["peak_vram_mib"] == 24100


@pytest.mark.asyncio
async def test_telemetry_1m_rollup_and_48h_pruning(tmp_path: Path) -> None:
    db_path = tmp_path / "chassis.sqlite"
    async with Database(db_path) as db:
        await db.migrate()
        repo = TelemetryRepository(db)

        now_ts = 1_800_000_000  # Aligned nicely; 48h = 172800s
        old_bucket = ((now_ts - 50 * 3600) // 60) * 60
        recent_ts = now_ts - 60

        # Insert 3 raw samples inside one old 1-minute bucket (older than 48h)
        for offset, (vram, temp, power, throttle) in enumerate(
            [(10000, 55, 200.0, 0), (12000, 62, 240.0, 0), (14000, 65, 280.0, 4)]
        ):
            ts = old_bucket + offset * 10
            await repo.insert_tick(
                HostTelemetrySample(
                    ts=ts,
                    ram_total_mib=65536,
                    ram_used_mib=16000,
                    ram_available_mib=49000,
                    swap_used_mib=0,
                    cpu_pct=15.0,
                ),
                [
                    GpuTelemetrySample(
                        ts=ts,
                        gpu_uuid="GPU-aaa",
                        pci_bus_id="0000:01:00.0",
                        vram_used_mib=vram,
                        vram_total_mib=24576,
                        temp_c=temp,
                        power_w=power,
                        throttle_mask=throttle,
                    )
                ],
            )

        # Insert 1 recent sample (within 48h) that must survive pruning
        await repo.insert_tick(
            HostTelemetrySample(
                ts=recent_ts,
                ram_total_mib=65536,
                ram_used_mib=18000,
                ram_available_mib=47000,
                swap_used_mib=0,
                cpu_pct=20.0,
            ),
            [
                GpuTelemetrySample(
                    ts=recent_ts,
                    gpu_uuid="GPU-aaa",
                    pci_bus_id="0000:01:00.0",
                    vram_used_mib=15000,
                    vram_total_mib=24576,
                    temp_c=60,
                    power_w=250.0,
                    throttle_mask=0,
                )
            ],
        )

        result = await repo.rollup_and_prune(now_ts=now_ts, retention_hours=48)
        assert result.rollup_buckets_written == 1
        assert result.host_rollup_buckets_written == 1
        assert result.gpu_samples_pruned == 3
        assert result.host_samples_pruned == 3

        rollups = await repo.query_gpu_rollups(gpu_uuid="GPU-aaa")
        assert len(rollups) == 1
        assert rollups[0]["bucket_ts"] == old_bucket
        assert rollups[0]["vram_used_avg_mib"] == 12000
        assert rollups[0]["vram_used_max_mib"] == 14000
        assert rollups[0]["temp_max_c"] == 65
        assert rollups[0]["power_avg_w"] == pytest.approx(240.0)
        assert rollups[0]["power_max_w"] == pytest.approx(280.0)
        assert rollups[0]["throttle_any"] == 1

        host_rollups = await repo.query_host_rollups()
        assert len(host_rollups) == 1
        assert host_rollups[0]["bucket_ts"] == old_bucket
        assert host_rollups[0]["ram_total_mib"] == 65536
        assert host_rollups[0]["ram_used_avg_mib"] == 16000
        assert host_rollups[0]["ram_used_max_mib"] == 16000
        assert host_rollups[0]["ram_available_min_mib"] == 49000
        assert host_rollups[0]["swap_used_max_mib"] == 0
        assert host_rollups[0]["cpu_avg_pct"] == pytest.approx(15.0)
        assert host_rollups[0]["cpu_max_pct"] == pytest.approx(15.0)

        remaining_gpu = await repo.recent_gpu_samples()
        assert len(remaining_gpu) == 1
        assert remaining_gpu[0]["ts"] == recent_ts

        remaining_host = await repo.recent_host_samples()
        assert len(remaining_host) == 1
        assert remaining_host[0]["ts"] == recent_ts


@pytest.mark.asyncio
async def test_telemetry_collector_and_vram_drift_alert(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    nvml = make_heterogeneous_dual_nvml()
    nvml.gpus[0].vram_used_mib = 22500  # Exceeds 20000 * 1.10 = 22000
    nvml.gpus[0].gpu_util_pct = 78
    nvml.gpus[0].mem_util_pct = 62
    nvml.gpus[1].gpu_util_pct = 14
    nvml.gpus[1].mem_util_pct = 9

    slot = RunConfig(
        config_id="slot-3090",
        status="ready",
        artifact_id="sha256:abc",
        engine_component="llama.cpp:llamAmpere",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=nvml.gpus[0].pci_bus_id,
                    gpu_uuid=nvml.gpus[0].uuid,
                )
            ],
            observed_peak_mib={"gpu0": 20000},
            calibrated_capacities_mib={"gpu0": 22400},
        ),
    )
    store.save_config(slot)

    async with Database(ws.db_path) as db:
        await db.migrate()
        seen_ticks = []

        async def _on_tick(snap):
            seen_ticks.append(snap)

        collector = TelemetryCollector(
            db,
            SettingsConfig(vram_drift_threshold_pct=10.0),
            nvml_backend=nvml,
            config_store=store,
            active_config_ids_provider=lambda: {"slot-3090"},
            on_tick=_on_tick,
        )
        snap = await collector.sample_once(now_ts=1_700_000_100)
        collector.shutdown_nvml()

        assert len(snap.gpus) == 2
        assert snap.gpus[0].gpu_util_pct == 78
        assert snap.gpus[0].mem_util_pct == 62
        assert snap.gpus[1].gpu_util_pct == 14
        assert snap.gpus[1].mem_util_pct == 9
        assert len(seen_ticks) == 1
        assert len(snap.vram_drift_alerts) == 1
        alert = snap.vram_drift_alerts[0]
        assert alert.config_id == "slot-3090"
        assert alert.live_vram_mib == 22500
        assert alert.excess_pct == pytest.approx(12.5)

        # Uncalibrated slot should not raise false alerts
        slot.status = "uncalibrated"
        assert detect_vram_drift(slot, snap.gpus) == []


@pytest.mark.asyncio
async def test_telemetry_collector_slots_cache_and_invalidation(
    tmp_path: Path, monkeypatch
) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_heterogeneous_dual_nvml()
    nvml.gpus[0].vram_used_mib = 18000

    slot = RunConfig(
        config_id="cached-slot",
        status="ready",
        artifact_id="sha256:cache",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=nvml.gpus[0].pci_bus_id,
                    gpu_uuid=nvml.gpus[0].uuid,
                )
            ],
            observed_peak_mib={"gpu0": 20000},
            calibrated_capacities_mib={"gpu0": 22400},
        ),
    )
    store.save_config(slot)

    calls = 0
    orig_list_slots = store.list_configs

    def _counting_list_configs():
        nonlocal calls
        calls += 1
        return orig_list_slots()

    monkeypatch.setattr(store, "list_configs", _counting_list_configs)

    async with Database(ws.db_path) as db:
        await db.migrate()
        collector = TelemetryCollector(
            db,
            SettingsConfig(vram_drift_threshold_pct=10.0),
            nvml_backend=nvml,
            config_store=store,
            active_config_ids_provider=lambda: {"cached-slot"},
        )
        await collector.sample_once(now_ts=1_700_000_200)
        await collector.sample_once(now_ts=1_700_000_201)
        assert calls == 1

        collector.invalidate_configs_cache()
        await collector.sample_once(now_ts=1_700_000_202)
        collector.shutdown_nvml()
        assert calls == 2
