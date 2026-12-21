PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE telemetry_host_samples (
    ts INTEGER NOT NULL PRIMARY KEY,           -- Unix epoch seconds
    ram_total_mib INTEGER NOT NULL,
    ram_used_mib INTEGER NOT NULL,
    ram_available_mib INTEGER NOT NULL,
    swap_used_mib INTEGER NOT NULL,
    cpu_pct REAL NOT NULL
);

CREATE TABLE telemetry_gpu_samples (
    ts INTEGER NOT NULL,
    gpu_uuid TEXT NOT NULL,
    pci_bus_id TEXT NOT NULL,
    vram_used_mib INTEGER NOT NULL,
    vram_total_mib INTEGER NOT NULL,
    bar1_used_mib INTEGER,
    temp_c INTEGER,
    fan_pct INTEGER,
    power_w REAL,
    power_limit_w REAL,
    sm_clock_mhz INTEGER,
    mem_clock_mhz INTEGER,
    pcie_gen INTEGER,
    pcie_width INTEGER,
    throttle_mask INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (ts, gpu_uuid)
);
CREATE INDEX idx_gpu_samples_uuid_ts ON telemetry_gpu_samples(gpu_uuid, ts);

CREATE TABLE telemetry_gpu_1m_rollups (
    bucket_ts INTEGER NOT NULL,                -- 60s aligned epoch
    gpu_uuid TEXT NOT NULL,
    pci_bus_id TEXT NOT NULL,
    vram_used_avg_mib INTEGER NOT NULL,
    vram_used_max_mib INTEGER NOT NULL,
    temp_max_c INTEGER,
    power_avg_w REAL,
    power_max_w REAL,
    throttle_any INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket_ts, gpu_uuid)
);

CREATE TABLE benchmark_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,                      -- queued | running | completed | failed | cancelled
    mode TEXT NOT NULL,                        -- target_ctx | speed_floor | probe | canary
    profile_name TEXT NOT NULL,
    slot_id TEXT,
    artifact_sha256 TEXT NOT NULL,
    config_json TEXT NOT NULL,                 -- Frozen sweep plan for checkpoint/resume
    summary_json TEXT
);

CREATE TABLE benchmark_trials (
    trial_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    status TEXT NOT NULL,                      -- pending | running | passed | failed | oom | skipped
    engine_component TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    offload_strategy TEXT NOT NULL,
    quality_shortcuts_json TEXT NOT NULL,
    n_ctx INTEGER NOT NULL,
    parallel INTEGER NOT NULL,
    prompt_fill_tokens INTEGER NOT NULL,
    kv_quant_k TEXT NOT NULL,
    kv_quant_v TEXT NOT NULL,
    concurrency INTEGER NOT NULL DEFAULT 1,
    power_cap_w REAL,
    client_ttft_ms REAL,
    client_effective_prefill_tps REAL,
    client_decode_tps REAL,
    client_wall_tps REAL,
    engine_prefill_tps REAL,
    engine_decode_tps REAL,
    engine_prompt_eval_ms REAL,
    prefix_restore_ttft_ms REAL,
    host_startup_rss_mib INTEGER,
    host_peak_rss_mib INTEGER,
    host_peak_rss_delta_mib INTEGER,
    toks_per_watt REAL,
    sanity_passed INTEGER,                     -- 0 | 1 | NULL
    sanity_details_json TEXT,
    flags_json TEXT NOT NULL,
    error_reason TEXT,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX idx_trials_run_seq ON benchmark_trials(run_id, seq);

CREATE TABLE benchmark_gpu_metrics (
    trial_id TEXT NOT NULL REFERENCES benchmark_trials(trial_id) ON DELETE CASCADE,
    gpu_uuid TEXT NOT NULL,
    pci_bus_id TEXT NOT NULL,
    gpu_name TEXT NOT NULL,
    vram_total_mib INTEGER NOT NULL,
    peak_vram_mib INTEGER NOT NULL,
    start_temp_c INTEGER,
    peak_temp_c INTEGER,
    avg_power_w REAL,
    power_limit_w REAL,
    throttle_mask INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (trial_id, gpu_uuid)
);

CREATE TABLE audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    category TEXT NOT NULL,                    -- router | update | power | lease | egress | drift | auth
    actor TEXT NOT NULL,                       -- user | daemon | plugin:<id> | cli
    action TEXT NOT NULL,
    target TEXT,
    details_json TEXT NOT NULL
);
CREATE INDEX idx_audit_ts ON audit_events(ts);
