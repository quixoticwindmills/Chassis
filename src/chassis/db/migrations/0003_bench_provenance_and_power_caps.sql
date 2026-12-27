-- Forward-only migration 0003: benchmark provenance + heterogeneous power caps.
-- Do not modify 0001_initial.sql or 0002_host_rollups.sql.

ALTER TABLE benchmark_runs ADD COLUMN os_platform TEXT;
ALTER TABLE benchmark_runs ADD COLUMN nvidia_driver_version TEXT;
ALTER TABLE benchmark_runs ADD COLUMN cuda_version TEXT;
ALTER TABLE benchmark_runs ADD COLUMN wddm_mode INTEGER;
ALTER TABLE benchmark_runs ADD COLUMN hardware_snapshot_json TEXT;

ALTER TABLE benchmark_trials ADD COLUMN power_caps_json TEXT;
ALTER TABLE benchmark_trials ADD COLUMN engine_variant TEXT;
ALTER TABLE benchmark_trials ADD COLUMN load_mode TEXT;
ALTER TABLE benchmark_trials ADD COLUMN speculative_json TEXT;
ALTER TABLE benchmark_trials ADD COLUMN template_sha256 TEXT;
ALTER TABLE benchmark_trials ADD COLUMN loras_json TEXT;
