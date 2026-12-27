# Chassis v1.0 — Implementation Plan

## 1. Repository & Package Layout

```text
chassis/
├── setup.md                               # Canonical agent-driven setup playbook (Phases 0–7, atomic --json CLI)
├── pyproject.toml                         # Python 3.12+, uv/Hatchling, entrypoints, dev/test extras
├── docs/
│   ├── SPEC.md                            # Canonical v1.0 specification
│   ├── ADD_ENGINE_GUIDE.md                # Human + coding-agent declarative engine authoring & tuning playbook
│   ├── ADD_MODEL_GUIDE.md                 # Human + coding-agent model onboarding & architecture playbook
│   ├── UPDATE_GUIDE.md                    # Human + coding-agent upstream update & assessment playbook
│   ├── upstream_compat.json               # Checked-in last-verified upstream release tags & notes
│   └── engine_manifest.schema.json        # Exported JSON Schema for EngineManifest YAML authoring & LSP validation
├── scripts/
│   ├── linux/chassis-priv-helper          # Root-owned, SHA-256-pinned clamped NVML power helper
│   ├── check_upstreams.py                 # Maintainer/agent live GitHub release, asset-pattern & binary contract auditor
│   └── hil_gpu_smoke.py                   # Real-GPU hardware-in-the-loop verification script
├── src/chassis/
│   ├── __init__.py
│   ├── cli/                               # Typer/Click CLI entrypoints
│   │   ├── main.py                        # chassis init|gui|daemon|engine|bench|update|template|lora|role|power|plugin
│   │   ├── worker_cmds.py                 # chassis _worker | _worker-stop | _sandbox-init
│   │   └── wizard/                        # Textual + Rich animated `chassis init` app
│   │       ├── app.py
│   │       ├── screens/                   # hardware_scan, workspace, engines, starter_models, security, smoke_test
│   │       └── widgets/                   # rig_assembly, hardware_bay_card, fit_meter, tachometer
│   ├── core/                              # Workspace, config store, atomic IO, secrets, recovery journal
│   │   ├── workspace.py                   # CHASSIS_HOME paths, UV_PYTHON_INSTALL_DIR / UV_CACHE_DIR enforcement
│   │   ├── models.py                      # Canonical Pydantic v2 schemas (Hardware, Slot, Role, Lock, Plugin, Lease)
│   │   ├── config_store.py                # Atomic YAML/JSON read/write for slots.d/*.yaml, roles.yaml, settings.json
│   │   ├── secrets.py                     # chmod 0600 secrets.env & llama-swap auth.yaml (sha256: hashed keys)
│   │   └── recovery.py                    # config/recovery_journal.json atomic journal & boot replay
│   ├── db/                                # SQLite WAL store & forward migrations
│   │   ├── engine.py                      # aiosqlite WAL connection pool, pragmas, busy_timeout
│   │   ├── migrations/
│   │   │   └── 0001_initial.sql           # Telemetry, 1m rollups, benchmarks, audit_events
│   │   └── repos/                         # telemetry_repo.py, benchmark_repo.py, audit_repo.py
│   ├── hardware/                          # Hardware discovery, telemetry & opt-in power control
│   │   ├── probe.py                       # pynvml N-GPU probe, SM arch, PCIe/P2P, display vs headless, host RAM
│   │   ├── drift.py                       # Boot comparison vs hardware.json -> needs_recalibration flagging
│   │   ├── telemetry.py                   # 1 Hz async collector + 48h rollup job + VRAM drift detector
│   │   └── power.py                       # OS-agnostic PowerController + Linux sudoers priv-helper backend
│   ├── engines/                           # Declarative YAML engine manifests, unified pipeline & provisioner
│   │   ├── base.py                        # EngineAdapter Protocol, LaunchSpec, DoctorResult, EngineTimings
│   │   ├── manifest.py                    # ComponentManifest & EngineManifest Pydantic v2 schemas + extends loader
│   │   ├── declarative.py                 # DeclarativeEngineAdapter, sandboxed native evaluator & per-GPU matcher
│   │   ├── provisioner.py                 # Unified EngineProvisioner (releases, git builds, versioned uv venvs)
│   │   ├── registry.py                    # Built-in + config/engines.d/ resolution with in-place hot-reload
│   │   └── builtins/                      # Bundled YAML manifests (components/llama-swap, llama.cpp, vllm, strata, ninfer, exllamav3)
│   ├── worker/                            # Supervisor shim (`chassis _worker`, `_worker-stop`, `_sandbox-init`)
│   │   ├── supervisor.py                  # Config synthesis, env allowlist, CUDA_VISIBLE_DEVICES=GPU-<uuid>
│   │   ├── containment_linux.py           # systemd --user scope + setsid/PR_SET_PDEATHSIG fallback
│   │   ├── containment_windows.py         # Win32 Job Object + Local\ChassisWorkerStop_<slot>_<port> named Event
│   │   ├── sandbox_linux.py               # bwrap --unshare-net builder + host TCP<->UDS bridge
│   │   ├── sandbox_init.py                # In-sandbox PID-1 stub (UDS <-> sandbox 127.0.0.1:<inner_port>)
│   │   └── nvml_barrier.py                # Pre-kill PID snapshotting + lazy-imported pynvml VRAM release barrier
│   ├── router/                            # llama-swap compiler, detached lifecycle & SSE event client
│   │   ├── compiler.py                    # slots.d + roles.yaml -> llama-swap.pending.yaml + -validate gate
│   │   ├── lifecycle.py                   # Sibling service start/attach/status/restart (-watch-config)
│   │   └── client.py                      # Admin HTTP client (pause/resume/unload/profiles) + /api/events SSE
│   ├── library/                           # Assets, parsers, templates, LoRAs, HF browser & EgressWatchdog
│   │   ├── artifacts.py                   # Local + zero-copy external root scanner, GGUF/EXL3/Basalt/NInfer parsers
│   │   ├── templates.py                   # Versioned .jinja registry + minja/jinja2 fixture dialect validator
│   │   ├── loras.py                       # Typed LoRA registry + GGUF/PEFT base-arch compatibility parser
│   │   ├── egress_watchdog.py             # Local logging HTTP/HTTPS proxy + domain allowlist + audit logging
│   │   ├── hf_downloader.py               # HF Hub search, async resumable multi-file/shard downloads, SHA-256 verification
│   │   └── starter_models.json            # Versioned VRAM-tiered starter catalog
│   ├── bench/                             # Pause-isolated tuning, auto-probes, sanity gate & matrix
│   │   ├── profiles/                      # Default declarative YAML profiles: quick.yaml, reasonable.yaml, exhaustive.yaml
│   │   ├── corpus.py                      # Deterministic non-repetitive code+prose prompt generator + nonce buster
│   │   ├── sse_metrics.py                 # Thinking-model-safe client SSE metrics + engine timings parser
│   │   ├── sanity.py                      # 1s structured JSON, factual QA & n-gram repetition-loop gate
│   │   ├── estimator.py                   # Analytical n_ctx/VRAM/RAM estimator (n_layer, head_dim, kv_quant, parallel)
│   │   ├── probes.py                      # Max-context/peak-VRAM/WDDM-spillover probe + fill-curve + capacity writeback
│   │   ├── runner.py                      # Pause-isolated ephemeral `_worker` sweep runner + SQLite checkpoint/resume
│   │   └── matrix.py                      # Privacy-scrubbed CSV/TSV/JSONL export/import + .chassis-recipe.json
│   ├── updates/                           # Upstream release fetch, flag/schema diff & canary harness
│   │   ├── fetcher.py                     # Release fetcher, SHA-256 staged install into data/bin/pkg/<comp>/<ver>/
│   │   ├── diff.py                        # --help / schema / llama-swap -validate contract differ
│   │   ├── canary.py                      # Ephemeral engine canary & ephemeral staged llama-swap contract canary
│   │   └── manager.py                     # assess / promote / rollback orchestration + JSON/MD report emitter
│   ├── ecosystem/                         # Leases, provenance & tab-based plugins
│   │   ├── leases.py                      # router_exclusive & ephemeral_worker lease coordinator + journal integration
│   │   ├── provenance.py                  # RoleAlias -> VirtualAlias -> Slot -> Artifact SHA-256 snapshot resolver
│   │   ├── plugins.py                     # plugin.json loader, scoped per-plugin Bearer tokens, proxy/iframe config
│   │   └── builtins/                      # Reference plugin manifests & ComfyUI llama-swap pool wiring templates
│   ├── daemon/                            # FastAPI control plane (`127.0.0.1:8420`)
│   │   ├── app.py                         # App factory, lifespan (recovery replay, telemetry, SSE, static SPA mount)
│   │   ├── security.py                    # Host/CSRF Origin middleware, Tailscale/Bearer auth, permission scopes
│   │   └── routes/                        # hardware, engines, slots, roles, router, bench, library, updates, leases, provenance, plugins, system, ws
│   └── web/dist/                          # Compiled React SPA static bundle (built from `web/`)
├── web/                                   # Vite + React 19 + TypeScript + Tailwind v4 + Lucide + TanStack
│   ├── package.json
│   ├── vite.config.ts
│   ├── public/manifest.webmanifest        # PWA manifest & icons
│   └── src/
│       ├── themes/                        # CSS variables: light, dark, catppuccin, tokyo-night, nord
│       ├── api/                           # Typed REST client + WS telemetry/events store
│       ├── components/                    # ServingDrawer, CommandPalette (Cmd/Ctrl+K), MemorySimulator, GpuHeaderPills
│       └── pages/                         # Launchpad, Models, Engines, Benchmarks (Matrix), Rig, Settings, PluginHost
└── tests/
    ├── fakes/                             # FakeNVML, FakeEngineServer (OpenAI+Anthropic SSE), FakeLlamaSwap
    ├── unit/                              # Compiler, estimator, SSE metrics, sanity, recovery, config schemas
    ├── contract/                          # Shared EngineAdapter contract suite run against every engine adapter
    ├── integration/                       # End-to-end worker, bwrap/JobObj, pause-isolated bench, lease & update canary
    └── e2e/                               # Playwright Web UI smoke tests
```

---

## 2. Phase 0 — Frozen Contracts (Lock Before Feature Code)

Locking these four contracts first lets every subsequent milestone build cleanly without schema churn.

### 2.1 SQLite WAL Schema (`src/chassis/db/migrations/0001_initial.sql`)

```sql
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
```

### 2.2 `EngineAdapter` Contract (`src/chassis/engines/base.py`)

Every engine family/variant implements one strict protocol:

```python
class EngineAdapter(Protocol):
    family: str                                # "llama.cpp" | "strata" | "ninfer" | "exllamav3"
    variant: str                               # "baseline" | "llamAmpere" | "basalt" | ...
    protocols: tuple[Literal["openai", "anthropic"], ...]
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"]
    requires_integer_cuda_mask: bool           # False -> CUDA_VISIBLE_DEVICES=GPU-<uuid>
    check_endpoint: str                        # e.g. "/health" or "/v1/models"

    def matches_hardware(self, hw: HardwareProfile) -> bool: ...
    def upstream_model_name(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None: ...
    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]: ...
    def build_launch_spec(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        binary_path: Path,
        port: int,
        hw: HardwareProfile,
        synth_dir: Path,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> LaunchSpec: ...                       # argv, env_overrides, synthesized_files, ro_bind_paths
    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult: ...
    def extract_engine_timings(self, payload: dict) -> EngineTimings | None: ...
    def list_supported_flags(self, binary_path: Path) -> set[str]: ...
```

### 2.3 Canonical Configuration & Recovery Journal Contracts

* **Atomic Writes:** Every YAML/JSON writer (`slots.d/<slot_id>.yaml`, `roles.yaml`, `upstream.lock.json`, `recovery_journal.json`, `llama-swap.pending.yaml`) writes to a sibling `.tmp.<pid>` file, `fsync`s, and atomically replaces (`os.replace`) with short retry backoff on Windows file locks.
* **Recovery Journal (`config/recovery_journal.json`):** Stores an append/clear transaction record of:
  * `baseline_power_limits_w: dict[pci_bus_id, int]`
  * `paused_slots: list[str]` (or `"*"` for global pause)
  * `auth_yaml_backup_path: str | None`
  * `active_leases: dict[lease_id, LeaseRecord]`
  * Replayed idempotently on daemon startup *before* opening API traffic.

---

## 3. Milestone-by-Milestone Build Order

### Milestone 1 — Workspace, Hardware Discovery, SQLite Store & Recovery Journal
**Goal:** `chassis` initializes a confined `CHASSIS_HOME`, discovers 1..N GPUs and host RAM, detects hardware drift, writes `hardware.json`, runs SQLite WAL migrations, and collects 1 Hz telemetry with rollups.

* **Files:** `core/workspace.py`, `core/models.py`, `core/config_store.py`, `core/secrets.py`, `core/recovery.py`, `db/engine.py`, `db/migrations/0001_initial.sql`, `db/repos/*`, `hardware/probe.py`, `hardware/drift.py`, `hardware/telemetry.py`.
* **Key Details:**
  * Enforce `UV_PYTHON_INSTALL_DIR=$CHASSIS_HOME/data/python` and `UV_CACHE_DIR=$CHASSIS_HOME/data/cache/uv` in a shared `uv_env()` helper used everywhere `uv` is invoked.
  * Normalize PCI Bus IDs to lowercase `0000:bb:dd.f`; detect display-attached GPUs (NVML display active / WDDM primary) and deduct configurable VRAM headroom; read usable host RAM excluding swap/zram.
  * Probe PCIe link gen/width and P2P BAR1 accessibility matrix across all GPU pairs.
  * Implement `hardware/drift.py` to compare live probe vs `config/hardware.json` (GPU added/removed, PCI Bus ID shift, driver version change) and mark affected `slots.d/*.yaml` as `status: needs_recalibration`.
  * Implement 1 Hz async telemetry collector writing to SQLite WAL + background 1-minute rollup & 48h raw-row pruning task.
  * Implement `secrets.py` managing `config/secrets.env` (`chmod 0600`) and `config/auth.yaml` (`chmod 0600`, `sha256:` hashed Bearer keys).
* **Verification:**
  * `pytest tests/unit/test_workspace.py tests/unit/test_models.py tests/unit/test_hardware_drift.py tests/unit/test_db_rollups.py` using `FakeNVML` (single GPU, heterogeneous dual GPU, PCI shift, driver upgrade, display vs headless).

---

### Milestone 2 — Worker Supervisor Shim (`_worker`) & Tier-1 `llama.cpp` Adapter
**Goal:** A real or fake `llama-server` process can be launched, isolated, gracefully stopped, and verified to have released all GPU VRAM cleanly on both Linux and Windows.

* **Files:** `engines/base.py`, `engines/manifest.py`, `engines/declarative.py`, `engines/registry.py`, `engines/builtins/`, `library/artifacts.py` (GGUF multi-shard header & tensor-table parser), `worker/supervisor.py`, `worker/containment_linux.py`, `worker/containment_windows.py`, `worker/sandbox_linux.py`, `worker/sandbox_init.py`, `worker/nvml_barrier.py`, `cli/worker_cmds.py`.
* **Key Details:**
  * **Strict Env Allowlist:** Build worker env from scratch (`PATH`, `CUDA_VISIBLE_DEVICES=GPU-<uuid>` or `CUDA_DEVICE_ORDER=PCI_BUS_ID` + ordinal indices when `requires_integer_cuda_mask=True`, cache dirs, validated `slot.runtime.extra_env`). Never inherit `os.environ` or `secrets.env`.
  * **Linux Containment:** Launch inside `systemd-run --user --scope` when user D-Bus is reachable; automatically fall back to `setsid` + `PR_SET_PDEATHSIG` + process-group `killpg` and `/proc` descendant discovery when user systemd is unavailable.
  * **Windows Containment & Stop Contract:** Launch inside a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), listen on named Event `Local\ChassisWorkerStop_<slot_id>_<port>` in a background thread, and implement `chassis _worker-stop --slot <id> --port <port>` to signal that event cleanly.
  * **Linux `bwrap --unshare-net` Two-Sided Bridge:** Mask `$HOME`, `config/`, `data/db/`, `$XDG_RUNTIME_DIR`, realpath `sudo`/`su`; `--ro-bind` `data/python`, engine binary, selected model/template/LoRA files, `/dev/nvidia*`; mount generous `--tmpfs /dev/shm`; bridge host TCP `127.0.0.1:${PORT}` ↔ `data/r/<8hex>/w.sock` ↔ in-sandbox `chassis _sandbox-init` ↔ engine `127.0.0.1:<inner_port>` with `TCP_NODELAY` and zero SSE chunk buffering.
  * **NVML VRAM-Release Barrier:** Snapshot all descendant PIDs from cgroup / `/proc` / Job Object *before* sending teardown signals, terminate with bounded forced-kill fallback, then lazy-import `pynvml` and poll compute + graphics running processes until all snapshotted PIDs clear all target GPUs (5–8s timeout).
  * **`llama.cpp` Family Adapter:** Implement `llama.cpp` baseline, `llama.cpp:llamAmpere` (`sm == 8.6`, card presets, `--moe-ram-mib`, DFlash2/MTP, P2P auto-gating), and `llama.cpp:custom`, including `--parallel`, `-ctk`/`-ctv`, `--lora-init-without-apply`, `--chat-template-file`, and GGUF header metadata parsing (`n_layer`, `n_head_kv`, `head_dim`, quant, arch).
* **Verification:**
  * `pytest tests/contract/test_adapter_llama_cpp.py tests/integration/test_worker_lifecycle.py`
  * Verify `bwrap` worker has zero outbound network access (`socket.connect` fails with `ENETUNREACH`), cannot read `config/secrets.env` or `$HOME`, streams SSE with zero buffering, and triggers NVML barrier cleanup before exit `0`.

---

### Milestone 3 — Decoupled `llama-swap` Compiler, Sibling Supervision & Control-Plane Daemon
**Goal:** End-to-end zero-hop serving works: slots, `VirtualAlias`es, and `RoleAlias` modes compile into validated `llama-swap.yaml`, `llama-swap` runs independently as a sibling service, and `chassis daemon` manages reloads and live state over FastAPI.

* **Files:** `router/compiler.py`, `router/lifecycle.py`, `router/client.py`, `daemon/app.py`, `daemon/security.py`, `daemon/routes/{hardware,slots,roles,router,ws}.py`.
* **Key Details:**
  * **Compiler Rules (`router/compiler.py`):**
    * Enforce global uniqueness across `slot_id ∪ alias_id ∪ role_id`.
    * Emit `includeAliasesInList: true`, `authFile`, integer MiB `capacity` pools (`gpu0..gpuN`, `ram`), and `hooks.on_startup` (`preload`, `profile`).
    * Emit parameterized `VirtualAlias` entries **only** in `filters.setParamsByID` (never duplicating them in `aliases:`); emit parameterless aliases in `aliases:`; emit `strip_params` to `filters.stripParams`.
    * Emit `config/roles.yaml` modes into `llama-swap` `profiles` (`pins:`).
    * Emit adapter `checkEndpoint` and optional `useModelName`; emit `cmdStop: chassis _worker-stop --slot <id> --port ${PORT}` on Windows.
    * For `uncalibrated` or `needs_recalibration` slots, emit conservative analytical fallback capacity (or full target GPU pool ceiling as exclusive lock)—never `{}`.
    * Mandatory pre-flight validation gate: run `llama-swap -config llama-swap.pending.yaml -validate` before promotion.
  * **Sibling Supervision (`router/lifecycle.py`):** Start/attach to detached `llama-swap` (`systemd --user` unit on Linux / detached process with lockfile on Windows) with `-watch-config`. Daemon restarts never kill `llama-swap`.
  * **SSE Client & Staged Reloads (`router/client.py`):** Maintain persistent SSE connection to `GET /api/events`; track live `ProcessStateChange`, `InFlightRequests`, and `ChatCompletionStats`. Stage config edits in `llama-swap.pending.yaml` while `in_flight > 0` and auto-promote when idle (or on explicit force-apply). Support live operating-mode switch via `PUT /api/profiles/active` when only role pins change.
  * **Control-Plane Hardening (`daemon/security.py`):** Bind `127.0.0.1:8420` by default; enforce strict `Host` header and CSRF `Origin` validation; support Tailscale identity headers + Bearer auth for remote access; multiplex 1 Hz telemetry + router events over `WS /api/v1/stream`.
* **Verification:**
  * `pytest tests/unit/test_router_compiler.py tests/integration/test_daemon_router_sync.py`
  * Smoke test verifying: `chassis daemon` restart leaves active `llama-swap` stream uninterrupted; `RoleAlias` (`coder`) resolves through `VirtualAlias` (`qwen4-35b:coding`) to `setParamsByID`; in-flight stream defers config reload until completion.

---

### Milestone 4 — Asset Registries, `EgressWatchdog` & Hugging Face Fast Downloader
**Goal:** Users can scan zero-copy external model directories, manage validated `.jinja` templates and typed LoRAs, and browse/download from Hugging Face with optional `HF_TOKEN`/Xet acceleration mediated through `EgressWatchdog`.

* **Files:** `library/artifacts.py`, `library/templates.py`, `library/loras.py`, `library/egress_watchdog.py`, `library/hf_downloader.py`, `daemon/routes/library.py`, `cli/main.py` (`template`, `lora` subcommands).
* **Key Details:**
  * **Artifacts:** Index `data/models/` + registered read-only external roots; support GGUF, `.basalt`, `.ninfer`, Strata pack, EXL3, safetensors, and companion drafter/`mmproj` files with SHA-256 digests and cached header metadata.
  * **Chat Templates:** Import from HF repo or local `.jinja` into `data/templates/`; run pre-flight dialect dry-run against a standard fixture (system prompt + multi-turn + tool call) checking both `minja` and `jinja2` compatibility; wire `--ro-bind` paths into `LaunchSpec`.
  * **Typed LoRAs:** Parse GGUF KV fields or PEFT `adapter_config.json` on import into `data/loras/` to tag format, rank, base architecture, and SHA-256; filter incompatible LoRAs out of slot binding APIs; enforce adapter `lora_capability` rules (`per_request` vs `stateful_exclusive`/`static_slot_only`).
  * **`EgressWatchdog`:** Lightweight local asyncio HTTP/CONNECT logging proxy with configurable domain allowlist (e.g., `huggingface.co`, `*.hf.co`, `github.com`, `objects.githubusercontent.com`) logging every allowed/blocked host into `audit_events`. Used specifically for downloads and networked plugins—never inside offline `bwrap` workers.
  * **HF Browser & Fast Downloader:** Search/browse repos, inspect quantized files/sizes, accept optional `HF_TOKEN` saved to `config/secrets.env`, enable HF Xet fast transfers, route through `EgressWatchdog`, stream download progress over `WS /api/v1/stream`, and verify SHA-256.
* **Verification:**
  * `pytest tests/unit/test_template_dialect.py tests/unit/test_lora_compat.py tests/integration/test_egress_watchdog.py`

---

### Milestone 5 — Pause-Isolated Tuning, Auto-Probes, Benchmarks, Power Control & Performance Matrix
**Goal:** Complete empirical tuning and calibration loop—analytical seeding, Mode A/B sweeps, WDDM spillover & mmap-aware capacity calibration, output-sanity gate, opt-in Linux power sweeps, and spreadsheet-format Performance Matrix export/import.

* **Files:** `bench/profiles/{quick,reasonable,exhaustive}.yaml`, `bench/corpus.py`, `bench/sse_metrics.py`, `bench/sanity.py`, `bench/estimator.py`, `bench/probes.py`, `bench/runner.py`, `bench/matrix.py`, `hardware/power.py`, `scripts/linux/chassis-priv-helper`, `daemon/routes/bench.py`, `cli/main.py` (`bench`, `power` subcommands).
* **Key Details:**
  * **Pause-Isolated Execution (`bench/runner.py`):** Acquire internal daemon lease → journal in `recovery_journal.json` → call `llama-swap` `POST /api/models/pause/:slot_id` (or global `pause`) → spawn ephemeral `chassis _worker` on private loopback port → checkpoint every trial to SQLite → `finally` teardown + `POST /api/models/resume` + journal clear.
  * **Analytical Seeding & Probing (`bench/estimator.py`, `bench/probes.py`):**
    * Compute analytical `n_ctx` from `n_layer`, `n_head_kv`, `head_dim`, weight bytes, KV bits, and `slot.runtime.parallel`.
    * Jump to ~85% of analytical target and refine empirically in 2–3 steps, triggering upper-bound stop on: (1) engine OOM/exit, (2) NVML VRAM crossing GPU pool ceiling, (3) post-prefill anonymous host RSS delta exceeding KV-spill tolerance (separating startup MoE/mmap weights from KV spillover while logging `--no-mmap`/`--load-mode`), or (4) >35–40% decode throughput cliff.
    * Apply exact clamped capacity formula:
      $$\text{calibrated\_mib} = \min\Big(\text{observed\_peak\_mib} + \max\big(512,\; \text{round}(\text{observed\_peak\_mib} \times \tfrac{\text{margin\_pct}}{100})\big),\; \text{pool\_capacity\_mib}\Big)$$
      Flag tight-headroom warning when $\text{pool\_capacity\_mib} - \text{observed\_peak\_mib} < 512$, and write `observed_peak_mib` + `calibrated_capacities_mib` back to `slots.d/<slot_id>.yaml`.
    * Implement Fill-Curve Probe (`10%`, `50%`, `85%` prompt fill) and Mode A (Target Context → Max Speed) / Mode B (Speed Floor → Context Sweet Spot) sweep planners.
  * **Benchmarking Rigor (`bench/corpus.py`, `bench/sse_metrics.py`, `bench/sanity.py`):**
    * Prepend unique random nonce on every Cold Prefill trial; measure Prefix-Cache Restore as a separate phase; draw prompts from deterministic non-repetitive mixed code + prose corpus.
    * Compute thinking-model-safe SSE metrics where $t_{\text{first\_token}}$ is the first non-empty `content` **or** `reasoning_content` delta; also store optional engine-reported `timings`.
    * Run 1-second output-sanity gate (structured JSON, short factual QA, n-gram repetition-loop check) on winning candidates and canaries.
  * **Opt-In Power Control (`hardware/power.py`, `scripts/linux/chassis-priv-helper`):** Root-owned SHA-256-verified helper enforcing NVML min/max bounds and combined-rig PSU cap; supports benchmark `power_limits_w` sweeps with baseline logged in `recovery_journal.json` and restored in `finally`.
  * **Performance Matrix (`bench/matrix.py`):** Privacy-scrubbed flat tidy schema (CSV/TSV/JSONL/Markdown), external sheet loader for side-by-side comparison, and `.chassis-recipe.json` export/import mapping rows onto local artifacts.
* **Verification:**
  * `pytest tests/unit/test_estimator.py tests/unit/test_sse_metrics.py tests/unit/test_sanity.py tests/unit/test_matrix_scrub.py tests/integration/test_bench_pause_isolation.py`
  * Verify crash-mid-sweep recovery replays `recovery_journal.json` to resume paused router slots and restore GPU power caps; verify resume continues from the last checkpointed SQLite trial.

---

### Milestone 6 — Remaining v1.0 Engine Adapters & Agent-Ready Update Harness
**Goal:** Full v1.0 multi-engine coverage validated against a single adapter contract suite, plus `chassis update assess|promote|rollback` and `docs/UPDATE_GUIDE.md`.

* **Files:** `engines/builtins/{strata,ninfer,exllamav3,vllm}/*.yaml`, `engines/provisioner.py`, `tests/contract/test_all_adapters.py`, `updates/{fetcher,diff,canary,manager}.py`, `daemon/routes/{engines,updates}.py`, `docs/UPDATE_GUIDE.md`.
* **Key Details:**
  * **Engine Adapters:**
    * **`Strata` family (`Strata`, `PolyStrata`, `pancake-strata`, `UnbiasedStrata`, `Strata:Basalt`):** JSON config synthesis in `data/r/<slot_hash>/engine_config.json`; explicit `quality_shortcuts` tracking (`tail_skip`, `thinking_loop_guard`); `Basalt` `sm_120` predicate, `basalt doctor` CUDA 13 `cuBLAS` check, `int8` KV cache, DFlash 2.
    * **`NInfer` family (official `sm_120a`/`sm_121a` + community forks):** TOML config synthesis (`ninfer-serve`), CUDA Graph decode, NVFP4/FP8/INT8 KV, MTP/DFlash2, shared-prefix caching, optional `ninfer-perplexity` hook.
    * **`ExLlamaV3` (`TabbyAPI`):** Isolated `uv`-managed venv inside `data/venvs/` using `data/python`, EXL3 artifact parsing, 2–8 bit KV quant, MoE CPU arena, `useModelName` mapping, `stateful_exclusive`/`static_slot_only` LoRA constraints.
  * **Shared Adapter Contract Suite:** Parameterized pytest suite verifying every adapter's `build_launch_spec`, config synthesis cleanup, `protocols`, `check_endpoint`, `upstream_model_name`, `quality_shortcuts`, `doctor()`, and `extract_engine_timings()`.
  * **Update & Assessment Protocol (`updates/*`):**
    * Stage candidate downloads with SHA-256 verification into `data/bin/pkg/<component>/<version>/` without touching `upstream.lock.json` or live slots.
    * Run `--help` / `doctor` / schema diff on engines and `llama-swap -config <tmp> -validate` on routers.
    * Run pause-isolated ephemeral engine canary (health, OpenAI/Anthropic SSE, template render, cache flush/restore, 1s sanity gate, `quick` bench diff vs SQLite baseline).
    * Run **ephemeral staged `llama-swap` canary** on a free loopback port verifying `authFile`, `pause`/`resume`, `profiles` (`RoleAlias` + `PUT /api/profiles/active`), `/api/events` SSE, `includeAliasesInList`, `useModelName`, `stripParams`, and `setParamsByID`.
    * Emit JSON + Markdown report; implement atomic `promote` and 1-command `rollback` (restarting sibling `llama-swap` only when promoting/rolling back `llama-swap`).
  * Author `docs/UPDATE_GUIDE.md` detailing exact steps for humans and coding agents to assess, adapt flag diffs, and promote new upstream releases.
* **Verification:**
  * `pytest tests/contract/test_all_adapters.py tests/integration/test_update_canary.py`

---

### Milestone 7 — Exclusive Evaluation Leases, Provenance API & Tab Plugin Ecosystem
**Goal:** Chariot, Canary, and ComfyUI (and third-party plugins) can integrate cleanly over versioned, permission-scoped APIs with ironclad resource isolation.

* **Files:** `ecosystem/{leases,provenance,plugins}.py`, `ecosystem/builtins/{chariot,canary,comfyui}.json`, `daemon/routes/{leases,provenance,plugins}.py`.
* **Key Details:**
  * **Leases (`ecosystem/leases.py`):**
    * `router_exclusive`: pause all non-leased slots sharing overlapping GPU/RAM pools (`POST /api/models/pause/:slot_id`), prevent idle eviction during harness pauses (active TTL keepalive or `Eval Mode` `ttl: 0`), optionally hot-reload `config/auth.yaml` (zero VRAM reload) to restrict `:8080` to the lessee's scoped token, lock rig power profile, journal all mutations in `recovery_journal.json`.
    * `ephemeral_worker`: pause conflicting pools and boot a private `chassis _worker` on an ephemeral loopback port, returning its isolated URL.
    * Enforce lease TTL expiration + heartbeat renewal + clean teardown on release or crash replay.
  * **Provenance (`ecosystem/provenance.py`):** `GET /api/v1/provenance/{target_id}` resolves `RoleAlias → VirtualAlias → Slot → Artifact` and returns an immutable JSON snapshot with SHA-256 digests of weights, template, LoRAs, engine component/version/binary SHA, resolved CLI/config flags, `quality_shortcuts`, GPU hardware profile, and NVIDIA driver version.
  * **Plugins (`ecosystem/plugins.py`):** Parse `plugin.json` manifests, validate `chassis_api_range`, mint scoped per-plugin Bearer tokens strictly enforced against declared `permissions`, mount first-party plugins via streaming reverse proxy `/plugins/<id>/*` (with theme CSS variable handoff and Tailscale passthrough) and third-party plugins via sandboxed iframe metadata. Include ComfyUI `llama-swap` pool registration template (`comfyui_auto`, `compat.ignoreWebsockets: true`, idle exclusions `/ws`, `/api/jobs`).
* **Verification:**
  * `pytest tests/integration/test_leases.py tests/integration/test_provenance.py tests/integration/test_plugin_permissions.py`
  * Verify a plugin without `leases:write` or `power:write` receives `403 Forbidden`; verify `router_exclusive` lease restores paused slots and original `auth.yaml` on expiry or simulated daemon crash.

---

### Milestone 8 — Animated Terminal Setup Wizard (`chassis init`) & Full CLI
**Goal:** Crisp cross-platform onboarding on Linux and Windows Terminal plus scriptable headless mode for automation and coding agents.

* **Files:** `cli/main.py`, `cli/wizard/{app.py,screens/*,widgets/*}`, `library/starter_models.json`.
* **Key Details:**
  * **Wizard Modes:** Interactive animated Textual/Rich TUI by default; `--no-anim`, `--plain` (auto-enabled on `NO_COLOR` or non-TTY), and `--non-interactive --config <yaml>` for headless automation.
  * **8 Guided Steps:**
    1. Concurrent rig-assembly ASCII/braille animation running in parallel with background hardware probes (zero artificial delay), popping live **Hardware Bay Cards** + P2P bridge indicators as GPUs resolve.
    2. `CHASSIS_HOME` selection + zero-copy external model root registration.
    3. Architecture-filtered engine selection (`Basalt`/`NInfer` highlighted on `sm_120`, `llamAmpere` on `sm_86`, `llama.cpp`+`Strata` universal), staged binary download / confined `uv` venv provisioning, and automatic `doctor` execution.
    4. VRAM-tiered `starter_models.json` picker with **"Skip / Use Existing Local Models"** pinned as #1 and a live segmented **VRAM + Host RAM Fit Meter** updating on cursor movement.
    5. Opt-in Linux `bwrap --unshare-net` sandboxing toggle with trade-off explanation.
    6. Opt-in Linux power helper installation guidance (zero-sudo telemetry by default).
    7. Networking & Security (`127.0.0.1` default, guided opt-in LAN + `auth.yaml`, private Tailscale Serve HTTPS `:443 → :8420`, `:8443 → :8080`).
    8. Optional 1–2 min `quick` smoke test with live terminal tok/s tachometer, sparkline, and thermal bar writing the first slot's calibrated capacity budget.
* **Agent Playbook:** Root `setup.md` (adjacent to `CONCEPT.md` / `IMPLEMENTATION.md` / `setup.sh`) documents the same setup as atomic `--json` CLI phases 0–7 (`init --workspace-only`, `hardware probe --save`, `engine catalog --match-hardware` / `install` / `doctor`, `library roots add` / `scan` / `starters --fit` / `download`, `slot create` / `role set`, `security configure` / `power verify`, `bench quick --calibrate` / `router start` / `daemon start`), locked to the real CLI by `tests/integration/test_setup_md_flow.py`.
* **Verification:**
  * `pytest tests/integration/test_wizard_headless.py` (Textual `Pilot` tests + `--non-interactive --config` E2E test + `--plain` non-TTY pipe test).
  * `pytest tests/integration/test_setup_md_flow.py` (exact `setup.md` `--json` sequence end-to-end against `FakeNVML` + fake GGUF + fake `llama-swap`).

---

### Milestone 9 — Lightweight React 19 + Tailwind v4 Web SPA (+ PWA)
**Goal:** Fast, jitter-free "Precision Instrument" Web UI (+ PWA) compiled into `src/chassis/web/dist/` and served statically by FastAPI.

* **Files:** `web/src/themes/*`, `web/src/api/*`, `web/src/components/*`, `web/src/pages/*`, `web/public/manifest.webmanifest`.
* **Key Details:**
  * **Design System:** `font-variant-numeric: tabular-nums` on every numeric readout; CSS token themes (**Light**, **Dark**, **Catppuccin**, **Tokyo Night**, **Nord**) + configurable muted model-family accents; compact N-GPU header pills with inline SVG micro-sparklines.
  * **Global UX:** Dockable/slide-over **Serving Drawer** (pinnable on ultrawide, compact pill on laptops); **`Ctrl/Cmd+K` Command Palette** (slot switch, VirtualAlias toggle, RoleAlias reassignment, Rig Mode switch, Quick Test, tab/plugin navigation); **Live Memory Budget Simulator** inside Slot Configure drawer.
  * **5 Core Tabs + Dynamic Plugin Rail:**
    1. **Launchpad:** Model/slot cards with VRAM+RAM fit bars, engine/template/LoRA/shortcut badges, RoleAlias pills, 1-click VirtualAlias switching, inline Quick Test drawer, protocol-aware Quick Connect snippets.
    2. **Benchmarks:** TanStack Table + Virtualized spreadsheet Performance Matrix (local SQLite + side-by-side imported external CSV/JSONL), multi-column sort, pill filters, pinned columns, delta highlights, expandable thermal details, sweep launcher, 1-click Copy TSV / Export CSV-Markdown / Apply Recipe to Slot.
    3. **Rig:** Live N-GPU instrument cards, PCIe/P2P topology graph, Host RAM/swap pressure, Named Rig Operating Modes switcher (`PUT /api/profiles/active`), optional power profile controls, live `/logs/stream` tailer.
    4. **Library:** Sub-views for Engines & Updates (staged diff report + 1-click promote/rollback), Chat Templates, LoRAs, and **In-App Hugging Face Browser & Xet Fast Downloader** (with optional `HF_TOKEN` save).
    5. **System:** Networking (Local/LAN/Tailscale), sandbox & `EgressWatchdog` audit viewer, Dynamic VRAM Drift alerts with 1-click recalibration, theme & UI personalization.
    6. **Dynamic Plugin Rail:** Automatically renders tabs from `GET /api/v1/plugins` (proxied first-party mount or sandboxed iframe).
* **Verification:**
  * `npm --prefix web run typecheck && npm --prefix web run build`
  * Playwright smoke suite (`tests/e2e/test_web_ui.py`) verifying all 5 tabs, theme switching, Command Palette, Matrix CSV import + Copy TSV, Slot Memory Simulator, and WebSocket live telemetry updates without layout shift.

---

## 4. Cross-Cutting Verification & CI Strategy

| Test Lane | Environment | What It Validates |
| --- | --- | --- |
| **Unit & Contract (`pytest`)** | Linux + Windows GitHub Actions (CPU-only, `FakeNVML` + `FakeEngineServer`) | Config models, router compiler rules (`setParamsByID` non-duplication, `profiles`, uncalibrated fallback, uniqueness), estimator math, SSE thinking-model metrics, sanity gate, privacy-scrubbed Matrix, recovery journal replay, and **all 4 engine adapters** against the shared contract suite |
| **OS Isolation & Integration** | Linux (real `bwrap` + `systemd --user` + fallback) & Windows (real Win32 Job Objects + named Events) | `chassis _worker` / `_worker-stop` lifecycle, `bwrap --unshare-net` zero-egress & two-sided UDS SSE streaming, `EgressWatchdog` allow/block proxy, pause-isolated benchmarks, lease rollback, staged `llama-swap` canary |
| **Web UI E2E (Playwright)** | Headless Chromium against live FastAPI + fake telemetry/router | SPA routing, PWA manifest, themes, `Ctrl/Cmd+K`, virtualized Matrix performance (10k rows), plugin iframe sandboxing |
| **Hardware-in-the-Loop (`scripts/hil_gpu_smoke.py`)** | Real Linux + NVIDIA & Windows + NVIDIA rigs (1-GPU & multi-GPU) | Real `pynvml` telemetry, real NVML VRAM-release barrier under back-to-back model swaps, real WDDM spillover detection, `llama.cpp` + `Strata`/`Basalt`/`NInfer`/`ExLlamaV3` live `quick` benchmark + sanity gate |
| **Phase 4 Gates** | CPU-only, `FakeNVML` + `FakeLlamaSwap` | Basalt/Basalt-Ampere + JSON Schema contract tests (`tests/contract/test_all_adapters.py`); migration `0003` + concurrency probing (`tests/unit/`); router admin token + ephemeral worker crash replay + Option B daemon auth + `bwrap` CUDA/host-PID barrier (`tests/integration/`); `tests/integration/test_setup_md_flow.py` executes the exact `setup.md` `--json` sequence and asserts every invoked command appears verbatim in `setup.md` |

### Security Verification Checklist (Gate Before v1.0 Tag)
* [ ] Zero secrets from `config/secrets.env` or `config/auth.yaml` present in any `chassis _worker` child process environment (`/proc/<pid>/environ` check).
* [ ] `bwrap --unshare-net` worker cannot reach host loopback outside its UDS bridge, external IPs, `$HOME`, `config/`, or `data/db/`.
* [ ] Non-localhost `Host` or cross-origin `Origin` mutating requests to `:8420` return `403`.
* [ ] `chassis-priv-helper` rejects arbitrary arguments, non-PCI IDs, and wattage outside NVML/PSU clamps.
* [ ] Hard-killing (`SIGKILL`) `chassis daemon` mid-benchmark or mid-lease cleanly restores GPU power limits, `auth.yaml`, and paused `llama-swap` slots on next boot.
