"""Repository for checkpointed benchmark runs, trials, and per-GPU metrics."""

from __future__ import annotations

import json
from typing import Any

from chassis.core.models import normalize_pci_bus_id, utc_now_iso
from chassis.db.engine import Database


class BenchmarkRepository:
    """CRUD and checkpoint/resume queries for benchmark tables."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def create_run(
        self,
        *,
        run_id: str,
        mode: str,
        profile_name: str,
        artifact_sha256: str,
        config: dict[str, Any],
        config_id: str | None = None,
        status: str = "queued",
        os_platform: str | None = None,
        nvidia_driver_version: str | None = None,
        cuda_version: str | None = None,
        wddm_mode: int | None = None,
        hardware_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        cur = await self.db.conn.execute("PRAGMA table_info(benchmark_runs)")
        _cols = {r["name"] for r in await cur.fetchall()}
        await cur.close()
        _prov = ["os_platform", "nvidia_driver_version", "cuda_version", "wddm_mode", "hardware_snapshot_json"] if "os_platform" in _cols else []
        _params: list[Any] = [run_id, now, now, status, mode, profile_name, config_id, artifact_sha256, json.dumps(config), None]
        if _prov:
            _params += [os_platform, nvidia_driver_version, cuda_version, None if wddm_mode is None else int(wddm_mode), json.dumps(hardware_snapshot) if hardware_snapshot is not None else None]
        async with self.db.transaction() as conn:
            await conn.execute(
                f"INSERT INTO benchmark_runs (run_id, created_at, updated_at, status, mode, profile_name, config_id, artifact_sha256, config_json, summary_json{''.join(', '+c for c in _prov)}) VALUES ({', '.join('?' * len(_params))})",
                tuple(_params),
            )
        run = await self.get_run(run_id)
        assert run is not None
        return run

    async def update_run_status(
        self,
        run_id: str,
        status: str,
        summary: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        summary_json = json.dumps(summary) if summary is not None else None
        async with self.db.transaction() as conn:
            if summary_json is not None:
                await conn.execute(
                    "UPDATE benchmark_runs SET status = ?, updated_at = ?, summary_json = ? WHERE run_id = ?",
                    (status, now, summary_json, run_id),
                )
            else:
                await conn.execute(
                    "UPDATE benchmark_runs SET status = ?, updated_at = ? WHERE run_id = ?",
                    (status, now, run_id),
                )

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        cur = await self.db.conn.execute(
            "SELECT * FROM benchmark_runs WHERE run_id = ?",
            (run_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return dict(row) if row is not None else None

    async def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = await self.db.conn.execute(
            "SELECT * FROM benchmark_runs ORDER BY created_at DESC LIMIT ?",
            (int(limit),),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in rows]

    async def create_trial(
        self,
        *,
        trial_id: str,
        run_id: str,
        seq: int,
        engine_component: str,
        engine_version: str,
        offload_strategy: str,
        quality_shortcuts: list[str],
        n_ctx: int,
        parallel: int,
        prompt_fill_tokens: int,
        kv_quant_k: str,
        kv_quant_v: str,
        concurrency: int = 1,
        power_cap_w: float | None = None,
        flags: dict[str, Any] | None = None,
        status: str = "pending",
        power_caps: dict[str, Any] | None = None,
        engine_variant: str | None = None,
        load_mode: str | None = None,
        speculative: dict[str, Any] | None = None,
        template_sha256: str | None = None,
        loras: list[Any] | None = None,
    ) -> None:
        cur = await self.db.conn.execute("PRAGMA table_info(benchmark_trials)")
        _cols = {r["name"] for r in await cur.fetchall()}
        await cur.close()
        _extra = ["power_caps_json", "engine_variant", "load_mode", "speculative_json", "template_sha256", "loras_json"] if "power_caps_json" in _cols else []
        _params: list[Any] = [trial_id, run_id, int(seq), status, engine_component, engine_version, offload_strategy, json.dumps(quality_shortcuts), int(n_ctx), int(parallel), int(prompt_fill_tokens), kv_quant_k, kv_quant_v, int(concurrency), power_cap_w, json.dumps(flags or {})]
        if _extra:
            _params += [json.dumps(power_caps) if power_caps is not None else None, engine_variant, load_mode, json.dumps(speculative) if speculative is not None else None, template_sha256, json.dumps(loras) if loras is not None else None]
        async with self.db.transaction() as conn:
            await conn.execute(
                f"INSERT INTO benchmark_trials (trial_id, run_id, seq, status, engine_component, engine_version, offload_strategy, quality_shortcuts_json, n_ctx, parallel, prompt_fill_tokens, kv_quant_k, kv_quant_v, concurrency, power_cap_w, flags_json{''.join(', '+c for c in _extra)}) VALUES ({', '.join('?' * len(_params))})",
                tuple(_params),
            )

    async def update_trial(self, trial_id: str, **fields: Any) -> None:
        allowed = {
            "status",
            "client_ttft_ms",
            "client_effective_prefill_tps",
            "client_decode_tps",
            "client_wall_tps",
            "engine_prefill_tps",
            "engine_decode_tps",
            "engine_prompt_eval_ms",
            "prefix_restore_ttft_ms",
            "host_startup_rss_mib",
            "host_peak_rss_mib",
            "host_peak_rss_delta_mib",
            "toks_per_watt",
            "sanity_passed",
            "sanity_details_json",
            "error_reason",
            "started_at",
            "finished_at",
            "power_caps_json", "engine_variant", "load_mode", "speculative_json", "template_sha256", "loras_json",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        set_clause = ", ".join(f"{col} = ?" for col in updates)
        params = [*updates.values(), trial_id]
        async with self.db.transaction() as conn:
            await conn.execute(
                f"UPDATE benchmark_trials SET {set_clause} WHERE trial_id = ?",
                params,
            )

    async def list_trials(self, run_id: str) -> list[dict[str, Any]]:
        cur = await self.db.conn.execute(
            "SELECT * FROM benchmark_trials WHERE run_id = ? ORDER BY seq ASC",
            (run_id,),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in rows]

    async def upsert_trial_gpu_metrics(
        self,
        trial_id: str,
        metrics: list[dict[str, Any]],
    ) -> None:
        if not metrics:
            return
        async with self.db.transaction() as conn:
            await conn.executemany(
                """
                INSERT OR REPLACE INTO benchmark_gpu_metrics (
                    trial_id, gpu_uuid, pci_bus_id, gpu_name, vram_total_mib,
                    peak_vram_mib, start_temp_c, peak_temp_c, avg_power_w,
                    power_limit_w, throttle_mask
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        trial_id,
                        m["gpu_uuid"],
                        normalize_pci_bus_id(m["pci_bus_id"]),
                        m["gpu_name"],
                        int(m["vram_total_mib"]),
                        int(m["peak_vram_mib"]),
                        m.get("start_temp_c"),
                        m.get("peak_temp_c"),
                        m.get("avg_power_w"),
                        m.get("power_limit_w"),
                        int(m.get("throttle_mask", 0)),
                    )
                    for m in metrics
                ],
            )

    async def get_trial_gpu_metrics(self, trial_id: str) -> list[dict[str, Any]]:
        cur = await self.db.conn.execute(
            "SELECT * FROM benchmark_gpu_metrics WHERE trial_id = ? ORDER BY pci_bus_id ASC",
            (trial_id,),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in rows]
