"""Phase 1 Step 1.2: 0001->0002->0003 forward migration, provenance, power caps."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from chassis.bench.matrix import export_matrix_csv, export_matrix_jsonl, query_local_matrix_rows
from chassis.core.models import GpuInfo, HardwareProfile, HostMemoryInfo
from chassis.db.engine import MIGRATIONS_DIR, Database
from chassis.db.repos.benchmark_repo import BenchmarkRepository


async def _columns(db: Database, table: str) -> set[str]:
    cur = await db.conn.execute(f"PRAGMA table_info({table})")
    cols = {r["name"] for r in await cur.fetchall()}
    await cur.close()
    return cols


@pytest.mark.asyncio
async def test_migration_0003_fresh_db(tmp_path: Path) -> None:
    async with Database(tmp_path / "fresh.sqlite") as db:
        assert await db.migrate() == [1, 2, 3, 4]
        assert await db.migrate() == []
        run_cols = await _columns(db, "benchmark_runs")
        trial_cols = await _columns(db, "benchmark_trials")
        for c in ("os_platform", "nvidia_driver_version", "cuda_version", "wddm_mode", "hardware_snapshot_json"):
            assert c in run_cols
        for c in ("power_caps_json", "engine_variant", "load_mode", "speculative_json", "template_sha256", "loras_json", "power_cap_w"):
            assert c in trial_cols


@pytest.mark.asyncio
async def test_migration_0003_preexisting_db(tmp_path: Path) -> None:
    mig_dir = tmp_path / "migs"
    mig_dir.mkdir()
    for name in ("0001_initial.sql", "0002_host_rollups.sql", "0003_bench_provenance_and_power_caps.sql"):
        shutil.copy(MIGRATIONS_DIR / name, mig_dir / name)
    async with Database(tmp_path / "old.sqlite") as db:
        assert await db.migrate(migrations_dir=mig_dir) == [1, 2, 3]
        assert await db.migrate() == [4]
        assert "config_id" in await _columns(db, "benchmark_runs")
        bench = BenchmarkRepository(db)
        await bench.create_run(run_id="legacy", mode="target_ctx", profile_name="quick",
                               artifact_sha256="a" * 64, config={})
        await bench.create_trial(trial_id="legacy-t1", run_id="legacy", seq=1,
                                 engine_component="llama.cpp:baseline", engine_version="b1",
                                 offload_strategy="vram_only", quality_shortcuts=[],
                                 n_ctx=4096, parallel=1, prompt_fill_tokens=256,
                                 kv_quant_k="q8_0", kv_quant_v="q8_0", power_cap_w=250.0)
        legacy = await bench.get_run("legacy")
        assert legacy["os_platform"] is None and legacy["wddm_mode"] is None
        trials = await bench.list_trials("legacy")
        assert trials[0]["power_caps_json"] is None and trials[0]["power_cap_w"] == 250.0


@pytest.mark.asyncio
async def test_provenance_and_heterogeneous_power_caps_roundtrip_and_export(tmp_path: Path) -> None:
    async with Database(tmp_path / "db.sqlite") as db:
        await db.migrate()
        bench = BenchmarkRepository(db)
        caps = {"0000:09:00.0": 200, "0000:0a:00.0": 350}
        await bench.create_run(
            run_id="run-3", mode="target_ctx", profile_name="quick", artifact_sha256="b" * 64,
            config={}, os_platform="Linux", nvidia_driver_version="580.65.06",
            cuda_version="13.0", wddm_mode=0, hardware_snapshot={"gpus": 2},
        )
        await bench.create_trial(
            trial_id="run-3-t1", run_id="run-3", seq=1, engine_component="vllm:baseline",
            engine_version="0.8.0", offload_strategy="vram_only", quality_shortcuts=[],
            n_ctx=8192, parallel=2, prompt_fill_tokens=1024, kv_quant_k="auto", kv_quant_v="auto",
            status="passed", power_cap_w=200.0, power_caps=caps, engine_variant="baseline",
            load_mode="mmap", speculative={"backend": "mtp", "spec": 4},
            template_sha256="c" * 64, loras=[{"name": "l1", "scaling": 1.0}],
        )
        run = await bench.get_run("run-3")
        assert run["os_platform"] == "Linux" and run["cuda_version"] == "13.0" and run["wddm_mode"] == 0
        assert json.loads(run["hardware_snapshot_json"]) == {"gpus": 2}
        trial = (await bench.list_trials("run-3"))[0]
        assert json.loads(trial["power_caps_json"]) == caps
        assert trial["engine_variant"] == "baseline" and trial["load_mode"] == "mmap"
        assert json.loads(trial["speculative_json"]) == {"backend": "mtp", "spec": 4}
        assert trial["template_sha256"] == "c" * 64
        assert json.loads(trial["loras_json"]) == [{"name": "l1", "scaling": 1.0}]
        hw = HardwareProfile(os_name="Linux", driver_version="580.65.06", cuda_version="13.0",
                             p2p_ready=False,
                             gpus=[GpuInfo(index=0, pool="gpu0", name="RTX 3090", gpu_uuid="GPU-0",
                                           pci_bus_id="0000:09:00.0", sm_major=8, sm_minor=6,
                                           sm_arch="sm_86", vram_total_mib=24576, vram_usable_mib=23552)],
                             host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000))
        rows = await query_local_matrix_rows(db, hw)
        assert rows and rows[0]["Power Caps (JSON)"] == json.dumps(caps, sort_keys=True)
        assert rows[0]["Engine Variant"] == "baseline" and rows[0]["Load Mode"] == "mmap"
        assert rows[0]["CUDA"] == "13.0" and rows[0]["WDDM Mode"] == 0
        assert "baseline" in export_matrix_csv(rows)
        assert json.loads(export_matrix_jsonl(rows).strip())["Load Mode"] == "mmap"
        from chassis.bench.matrix import normalize_matrix_row_for_ui

        ui_row = normalize_matrix_row_for_ui(rows[0])
        assert ui_row["power_cap_w"] == 200.0
        assert json.loads(ui_row["power_caps_json"]) == caps
        assert ui_row["artifact_sha256"] == "b" * 64
