"""Telemetry sample storage, 1-minute rollup aggregation, and 48h pruning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from chassis.core.models import normalize_pci_bus_id
from chassis.db.engine import Database


@dataclass
class HostTelemetrySample:
    ts: int
    ram_total_mib: int
    ram_used_mib: int
    ram_available_mib: int
    swap_used_mib: int
    cpu_pct: float


@dataclass
class GpuTelemetrySample:
    ts: int
    gpu_uuid: str
    pci_bus_id: str
    vram_used_mib: int
    vram_total_mib: int
    bar1_used_mib: int | None = None
    temp_c: int | None = None
    fan_pct: int | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    sm_clock_mhz: int | None = None
    mem_clock_mhz: int | None = None
    pcie_gen: int | None = None
    pcie_width: int | None = None
    throttle_mask: int = 0
    gpu_util_pct: int | None = None
    mem_util_pct: int | None = None


@dataclass
class RollupResult:
    cutoff_bucket_ts: int
    rollup_buckets_written: int
    gpu_samples_pruned: int
    host_samples_pruned: int
    host_rollup_buckets_written: int = 0


class TelemetryRepository:
    """Persists 1 Hz host/GPU telemetry samples and performs 1-minute rollups."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def insert_tick(
        self,
        host: HostTelemetrySample,
        gpus: list[GpuTelemetrySample],
    ) -> None:
        """Insert one 1 Hz host + N-GPU telemetry tick atomically."""
        async with self.db.transaction() as conn:
            await conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_host_samples
                    (ts, ram_total_mib, ram_used_mib, ram_available_mib, swap_used_mib, cpu_pct)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(host.ts),
                    int(host.ram_total_mib),
                    int(host.ram_used_mib),
                    int(host.ram_available_mib),
                    int(host.swap_used_mib),
                    float(host.cpu_pct),
                ),
            )
            if gpus:
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO telemetry_gpu_samples (
                        ts, gpu_uuid, pci_bus_id, vram_used_mib, vram_total_mib,
                        bar1_used_mib, temp_c, fan_pct, power_w, power_limit_w,
                        sm_clock_mhz, mem_clock_mhz, pcie_gen, pcie_width, throttle_mask
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            int(g.ts),
                            g.gpu_uuid,
                            normalize_pci_bus_id(g.pci_bus_id),
                            int(g.vram_used_mib),
                            int(g.vram_total_mib),
                            g.bar1_used_mib,
                            g.temp_c,
                            g.fan_pct,
                            g.power_w,
                            g.power_limit_w,
                            g.sm_clock_mhz,
                            g.mem_clock_mhz,
                            g.pcie_gen,
                            g.pcie_width,
                            int(g.throttle_mask),
                        )
                        for g in gpus
                    ],
                )

    async def recent_host_samples(self, limit: int = 300) -> list[dict[str, Any]]:
        cur = await self.db.conn.execute(
            "SELECT * FROM telemetry_host_samples ORDER BY ts DESC LIMIT ?",
            (int(limit),),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in reversed(rows)]

    async def recent_gpu_samples(
        self,
        *,
        gpu_uuid: str | None = None,
        since_ts: int | None = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if gpu_uuid is not None:
            clauses.append("gpu_uuid = ?")
            params.append(gpu_uuid)
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(int(since_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        cur = await self.db.conn.execute(
            f"SELECT * FROM telemetry_gpu_samples {where} ORDER BY ts DESC LIMIT ?",
            params,
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in reversed(rows)]

    async def query_gpu_rollups(
        self,
        *,
        gpu_uuid: str | None = None,
        since_ts: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if gpu_uuid is not None:
            clauses.append("gpu_uuid = ?")
            params.append(gpu_uuid)
        if since_ts is not None:
            clauses.append("bucket_ts >= ?")
            params.append(int(since_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        cur = await self.db.conn.execute(
            f"SELECT * FROM telemetry_gpu_1m_rollups {where} ORDER BY bucket_ts ASC LIMIT ?",
            params,
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in rows]

    async def query_host_rollups(
        self,
        *,
        since_ts: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since_ts is not None:
            clauses.append("bucket_ts >= ?")
            params.append(int(since_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        cur = await self.db.conn.execute(
            f"SELECT * FROM telemetry_host_1m_rollups {where} ORDER BY bucket_ts ASC LIMIT ?",
            params,
        )
        rows = await cur.fetchall()
        await cur.close()
        return [dict(r) for r in rows]

    async def rollup_and_prune(
        self,
        *,
        now_ts: int | None = None,
        retention_hours: int = 48,
    ) -> RollupResult:
        """Roll up raw GPU & host samples older than `retention_hours` into 1m buckets and prune raw rows."""
        now = int(time.time()) if now_ts is None else int(now_ts)
        cutoff_raw = now - retention_hours * 3600
        # Align to a strict 60-second boundary so rolled-up buckets are always complete
        cutoff_bucket_ts = (cutoff_raw // 60) * 60

        async with self.db.transaction() as conn:
            cur = await conn.execute(
                """
                SELECT
                    (ts / 60) * 60 AS bucket_ts,
                    gpu_uuid,
                    MAX(pci_bus_id) AS pci_bus_id,
                    CAST(ROUND(AVG(vram_used_mib)) AS INTEGER) AS vram_used_avg_mib,
                    MAX(vram_used_mib) AS vram_used_max_mib,
                    MAX(temp_c) AS temp_max_c,
                    AVG(power_w) AS power_avg_w,
                    MAX(power_w) AS power_max_w,
                    MAX(CASE WHEN throttle_mask != 0 THEN 1 ELSE 0 END) AS throttle_any
                FROM telemetry_gpu_samples
                WHERE ts < ?
                GROUP BY bucket_ts, gpu_uuid
                """,
                (cutoff_bucket_ts,),
            )
            buckets = await cur.fetchall()
            await cur.close()

            if buckets:
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO telemetry_gpu_1m_rollups (
                        bucket_ts, gpu_uuid, pci_bus_id,
                        vram_used_avg_mib, vram_used_max_mib,
                        temp_max_c, power_avg_w, power_max_w, throttle_any
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            int(b["bucket_ts"]),
                            b["gpu_uuid"],
                            b["pci_bus_id"],
                            int(b["vram_used_avg_mib"]),
                            int(b["vram_used_max_mib"]),
                            b["temp_max_c"],
                            b["power_avg_w"],
                            b["power_max_w"],
                            int(b["throttle_any"]),
                        )
                        for b in buckets
                    ],
                )

            cur_h_rollup = await conn.execute(
                """
                SELECT
                    (ts / 60) * 60 AS bucket_ts,
                    MAX(ram_total_mib) AS ram_total_mib,
                    CAST(ROUND(AVG(ram_used_mib)) AS INTEGER) AS ram_used_avg_mib,
                    MAX(ram_used_mib) AS ram_used_max_mib,
                    MIN(ram_available_mib) AS ram_available_min_mib,
                    MAX(swap_used_mib) AS swap_used_max_mib,
                    AVG(cpu_pct) AS cpu_avg_pct,
                    MAX(cpu_pct) AS cpu_max_pct
                FROM telemetry_host_samples
                WHERE ts < ?
                GROUP BY bucket_ts
                """,
                (cutoff_bucket_ts,),
            )
            host_buckets = await cur_h_rollup.fetchall()
            await cur_h_rollup.close()

            if host_buckets:
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO telemetry_host_1m_rollups (
                        bucket_ts, ram_total_mib,
                        ram_used_avg_mib, ram_used_max_mib,
                        ram_available_min_mib, swap_used_max_mib,
                        cpu_avg_pct, cpu_max_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            int(b["bucket_ts"]),
                            int(b["ram_total_mib"]),
                            int(b["ram_used_avg_mib"]),
                            int(b["ram_used_max_mib"]),
                            int(b["ram_available_min_mib"]),
                            int(b["swap_used_max_mib"]),
                            float(b["cpu_avg_pct"]),
                            float(b["cpu_max_pct"]),
                        )
                        for b in host_buckets
                    ],
                )

            cur_gpu = await conn.execute(
                "DELETE FROM telemetry_gpu_samples WHERE ts < ?",
                (cutoff_bucket_ts,),
            )
            gpu_pruned = cur_gpu.rowcount if cur_gpu.rowcount is not None else 0
            await cur_gpu.close()

            cur_host = await conn.execute(
                "DELETE FROM telemetry_host_samples WHERE ts < ?",
                (cutoff_bucket_ts,),
            )
            host_pruned = cur_host.rowcount if cur_host.rowcount is not None else 0
            await cur_host.close()

        return RollupResult(
            cutoff_bucket_ts=cutoff_bucket_ts,
            rollup_buckets_written=len(buckets),
            gpu_samples_pruned=gpu_pruned,
            host_samples_pruned=host_pruned,
            host_rollup_buckets_written=len(host_buckets),
        )
