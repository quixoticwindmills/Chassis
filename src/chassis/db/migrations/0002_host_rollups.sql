CREATE TABLE IF NOT EXISTS telemetry_host_1m_rollups (
    bucket_ts INTEGER NOT NULL PRIMARY KEY,    -- 60s aligned epoch
    ram_total_mib INTEGER NOT NULL,
    ram_used_avg_mib INTEGER NOT NULL,
    ram_used_max_mib INTEGER NOT NULL,
    ram_available_min_mib INTEGER NOT NULL,
    swap_used_max_mib INTEGER NOT NULL,
    cpu_avg_pct REAL NOT NULL,
    cpu_max_pct REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_host_rollups_bucket_ts ON telemetry_host_1m_rollups(bucket_ts);
