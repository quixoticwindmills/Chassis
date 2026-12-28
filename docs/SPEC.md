# Chassis — Concept & Technical Specification (v1.0)

## 1. Objective & Product Vision

**Chassis** is a generalizable, hardware-adaptive local LLM serving and optimization control plane built for power users on **Linux + NVIDIA** and **Windows + NVIDIA**, scaling cleanly from a single consumer GPU to multi-GPU and heterogeneous rigs.

Running local models at peak performance today requires juggling fragmented inference engines, conflicting Python environments, brittle router configs, guessed VRAM budgets, and manual flag tuning across rapidly evolving releases. Chassis sits above the inference router and model engines as a unified operational layer that:

* **Adapts to host hardware automatically**—discovering 1 to $N$ GPUs, compute capabilities (SM architectures), PCIe topology, peer-to-peer (P2P) readiness, display vs. headless VRAM headroom, and usable system RAM without hardcoded machine assumptions.
* **Tunes local serving empirically**—measuring real prefill and decode speeds across filled context lengths, concurrency settings, user-chosen KV cache quantizations, and hybrid MoE RAM/tier offloading, then writing observed peak memory usage directly back into router capacity budgets.
* **Standardizes customization and engine maintenance**—managing model artifacts, custom chat templates, LoRA stacks, role bindings, declarative benchmark profiles, and upstream engine updates as versioned, SHA-256-tracked assets.
* **Provides a stable foundation for an ecosystem**—exposing versioned control APIs, exclusive evaluation leases, provenance snapshots, and tab-based UI extension points so companion tools such as **Chariot** (exhaustive quality benchmarking), **Canary** (custom chat interface), and **ComfyUI** plug in cleanly.

### Core Design Principles & Boundaries

* **LLM-Centric Core:** Core engine adapters target local LLM inference. Non-LLM workloads (such as ComfyUI for image generation) are supported through the plugin system sharing the same GPU resource pools.
* **No Built-In Abliteration Tooling:** Chassis includes no refusal-vector extraction, conversion, or polarity-probing utilities. Model alignment and uncensoring remain entirely with the underlying weights and native engine capabilities.
* **Hop Semantics:** Unboxed serving is zero-hop; opt-in `bwrap --unshare-net` adds one local loopback↔UDS hop (host bridge ↔ in-sandbox `sandbox_init.py`), with no extra OS binary dependencies.
* **Zero-Hop Inference Hot Path:** API clients communicate directly with the inference router (`llama-swap`), never proxying token streams through Chassis's FastAPI control plane.
* **Fault-Isolated Control Plane:** `llama-swap` runs as a decoupled sibling service rather than a child of `chassis daemon`, ensuring daemon restarts or upgrades never interrupt active token streams or unload VRAM.
* **Deterministic Power-User Transparency:** Every tuning sweep, probe, shortcut flag, and generated router config is human-readable, inspectable, and editable—never an opaque black box.

---

## 2. System Architecture & Domain Model

### Process & Port Topology

```text
  INFERENCE PLANE (Zero-Hop Hot Path)                CONTROL PLANE (Management & Ecosystem)
 ┌──────────────────────────────────────┐           ┌────────────────────────────────────────────┐
 │ External Clients (OpenCode, Claude   │           │ Web SPA / PWA, CLI, & Tab Plugins          │
 │ Code, SillyTavern, Canary, Chariot)  │           │ (Chariot, Canary, ComfyUI)                 │
 └──────────────────┬───────────────────┘           └─────────────────────┬──────────────────────┘
                    │ HTTP / SSE (authFile Bearer)                        │ HTTP / WS (127.0.0.1:8420
                    │ 127.0.0.1:8080 (or LAN /                            │ or Tailscale HTTPS :443)
                    │ Tailscale HTTPS :8443)                              ▼
                    ▼                               ┌────────────────────────────────────────────┐
 ┌──────────────────────────────────────┐           │ Chassis Daemon (FastAPI + asyncio)         │
 │ llama-swap (Decoupled Sibling Svc)   │◄──────────┤  • Router Compiler (-validate) & Reloader  │
 │  • Pools: gpu0..gpuN, ram            │ Admin API │  • Persistent /api/events SSE Subscriber   │
 │  • Profiles (RoleAlias / Rig Modes)  │ + Pause + │  • 1 Hz pynvml + Host Telemetry Collector  │
 │  • Filters: setParamsByID / strip    │/api/events│  • Ephemeral Sweep / Auto-Probe Runner     │
 │  • Endpoints: /v1/*, /logs/stream    │   (SSE)   │  • Lease Manager & Provenance API          │
 └──────────────────┬───────────────────┘           │  • Scoped Plugin Proxy (/plugins/<id>/)    │
                    │ spawns via cmd / cmdStop      │  • EgressWatchdog (Downloads / Plugins)    │
                    ▼                               └──────┬─────────────────────┬───────────────┘
 ┌──────────────────────────────────────┐                  │                     │
 │ chassis _worker (Supervisor Shim)    │                  ▼                     ▼
 │  • Linux systemd scope / setsid      │         ┌──────────────────┐  ┌────────────────────────┐
 │    or Windows Job Object             │         │ SQLite WAL Store │  │ Opt-In PowerController │
 │  • Ephemeral engine config synthesis │         │ (chassis.sqlite) │  │ (Clamped Root Helper)  │
 │  • Allowlisted env & opt-in bwrap    │         └──────────────────┘  └────────────────────────┘
 │    (two-sided TCP <-> UDS bridge)    │
 │  • Pre-kill PID snapshot + NVML      │
 │    VRAM-release barrier              │
 └──────────────────┬───────────────────┘
                    ▼
 ┌──────────────────────────────────────┐
 │ Inference Engine Process             │
 │ (llama.cpp / Strata / NInfer /       │
 │  ExLlamaV3 TabbyAPI)                 │
 └──────────────────────────────────────┘
```

### Four-Tier Domain Model

Chassis separates immutable weights, running engine processes, parameterized model views, and model-agnostic client roles into four explicit entities:

1. **`ModelArtifact` & `ModelFamily`:** An immutable set of weight files on disk (GGUF, `.basalt` pack, `.ninfer` v3 container, Strata pack, EXL3, or safetensors directory, plus optional companion drafters, vision `mmproj`, audio/media, or PLE tables), residing either in `CHASSIS_HOME/data/models/` or an enrolled zero-copy external root. Indexed with parsed header metadata (`format`, `arch`, `n_layer`, `n_head_kv`, `head_dim`, `quant`, file size) and SHA-256 digest, and grouped into `ModelFamily` metadata (`config/model_families.json`) for family-level companion attachment and apples-to-apples engine comparisons.
2. **`Slot` (Launch Config):** A concrete, runnable engine configuration stored in `config/slots.d/<slot_id>.yaml`, binding a `ModelArtifact`, an `EngineVariant`, a static GPU/RAM `Placement`, concurrency (`parallel`), `reasoning_mode`, `sampler` defaults, `role_id`, `starred`, `display_name`, an optional `ChatTemplate`, any startup-loaded `LoRAs`, scheduling parameters (`evict_cost`, `ttl_seconds`, `preload`), engine CLI flags/config overrides/env vars, explicit `quality_shortcuts` metadata, and empirically calibrated memory budgets (`observed_peak_mib` and `calibrated_capacities_mib`).
3. **`VirtualAlias` *(opt-in power-user overlay)*:** A zero-reload, client-facing parameterized model ID compiled into `llama-swap`'s `filters.setParamsByID` (or `aliases:` when parameterless) over a backing `Slot` (e.g., `qwen4-35b:thinking`, `qwen4-35b:coding`). **Precedence:** Default UI onboarding uses the clean 3-tier hierarchy (`Role → Slot → Variant`) with `sampler` and `reasoning_mode` compiled into the Slot's engine startup config; when a client explicitly targets a `VirtualAlias`, `setParamsByID` overlays per-request JSON fields on top of the Slot's startup defaults. `strip_params` is strictly slot-scoped (`slot.runtime.strip_params` → `filters.stripParams`).
4. **`RoleAlias` & Rig Operating Modes:** Stable, model-agnostic names (`coding`, `creative`, `planning`, `fast`, plus non-API organization categories like `experimental`) grouped under Named Rig Operating Modes (*Daily Driver*, *Max Throughput*, *Eval Mode*) in `config/roles.yaml`. Compiled directly into `llama-swap`'s native `profiles` (`pins:` + `hooks.on_startup.profile`), allowing roles to target either a `Slot` or a `VirtualAlias` and enabling live mode switching via `PUT /api/profiles/active` without reloading weights.

### Distribution & Self-Contained Workspace (`CHASSIS_HOME`)

* **Installation:** Installed via `uv tool install chassis` (or editable `git clone` for developers and coding agents), exposing the `chassis` CLI (`version`, `init`, `gui`, `daemon`, `engine` [`list`, `show`, `schema`, `fork`, `validate`, `install`, `doctor`, `canary`], `bench`, `update`, `template`, `lora`, `role`, `power`, `plugin`).
* **Confined Workspace:** All runtime state lives inside one user-selected `CHASSIS_HOME` directory (canonical default `~/.local/share/chassis` on Linux/macOS and `%USERPROFILE%\.local\share\chassis` on Windows; existing legacy `~/.chassis` workspaces remain auto-detected when no explicit flag, `CHASSIS_HOME` env var, or `.chassis-home` pointer is set):
  * `config/` — `hardware.json`, `settings.json`, `slots.d/<slot_id>.yaml`, `roles.yaml`, `upstream.lock.json`, `recovery_journal.json`, `llama-swap.yaml` (+ `.pending.yaml`), `auth.yaml` (`chmod 0600`), `bench_profiles/`, and `secrets.env` (`chmod 0600`).
  * `data/bin/pkg/<component>/<version>/` — SHA-256-verified engine and router binaries. Chassis uses no OS filesystem symlinks (ensuring atomic, zero-elevation promotion and rollback on both Linux and Windows); active binary paths are resolved directly from `upstream.lock.json` when compiling `llama-swap.yaml`.
  * `data/python/` & `data/venvs/` — Isolated `uv`-managed Python virtual environments per Python engine. Every `uv` invocation enforces `UV_PYTHON_INSTALL_DIR=$CHASSIS_HOME/data/python` and `UV_CACHE_DIR=$CHASSIS_HOME/data/cache/uv` so standalone Python interpreters remain confined inside `CHASSIS_HOME` (never symlinking into `$HOME`, keeping `CHASSIS_HOME` portable and ensuring Linux `bwrap` sandboxes stay intact when `$HOME` is masked).
  * `data/models/`, `data/templates/`, `data/loras/` — Local managed asset registries.
  * `data/db/chassis.sqlite` — SQLite WAL store for telemetry, benchmarks, and audit events.
  * `data/cache/`, `data/logs/`, `data/r/` — Persistent prompt caches, Hugging Face cache, per-slot logs, ephemeral synthesized engine configs, PID/lockfiles, and short-path Linux sandbox sockets.
* **Zero-Copy External Model Roots:** Users can register existing local model directories as read-only roots so Chassis scans and serves existing weight libraries without duplicating files.

---

## 3. Execution, Routing & Engine Layer

### Decoupled Router Lifecycle, Compiler Contracts & Event Stream (`llama-swap`)

* **Decoupled Sibling Supervision:** `llama-swap` runs independently of `chassis daemon`—launched as a detached sibling process with a PID/start-time lockfile (with optional Linux `systemd --user` unit generation via `render_systemd_user_unit`) and `-watch-config`. `chassis daemon` attaches to `llama-swap` over HTTP and `/api/events` SSE; restarting or upgrading `chassis daemon` never drops active client streams or unloads GPU memory. Chassis restarts `llama-swap` only during explicit router upgrades (`chassis update promote llama-swap`).
* **Static Placement & Dynamic Pool Calibration:** On startup and wizard init, Chassis inspects every NVIDIA GPU via `pynvml`, detects display-attached GPUs (reserving configurable desktop/compositor headroom) vs. headless GPUs, and measures usable host RAM (excluding swap/zram). Each `Slot` binds statically to declared target GPU UUIDs while `llama-swap`'s `capacity` router schedules integer MiB pools across `gpu0..gpuN` and `ram` using per-slot `evict_cost`, `ttl_seconds`, and `preload` (`hooks.on_startup.preload`).
* **Safe Uncalibrated Capacity Fallback:** A slot that is uncalibrated or flagged `needs_recalibration` never emits empty `capacities: {}` (which `llama-swap` treats as zero cost and may co-load into an OOM). Until empirical calibration completes, the compiler emits a conservative fallback budget—the analytical header estimate + margin clamped to the pool ceiling, or the full target GPU pool ceiling as an exclusive safety lock when headers cannot be parsed.
* **VirtualAlias, RoleAlias & Filter Compilation:**
  * Parameterized `VirtualAlias` entries compile **exclusively** into `filters.setParamsByID` (which implicitly registers each ID as a routable alias in `llama-swap`), preventing duplicate-alias validation errors. Parameterless aliases compile into `aliases:`. Top-level `includeAliasesInList: true` exposes aliases in `/v1/models`.
  * Optional `strip_params` on a `Slot` or `VirtualAlias` compiles to `filters.stripParams`, ensuring external clients sending hardcoded sampling defaults do not silently override tuned slot settings.
  * `RoleAlias` definitions and Named Rig Operating Modes in `config/roles.yaml` compile directly into `llama-swap`'s `profiles` (`pins:` + `hooks.on_startup.profile`). Because profiles resolve prior to aliases and `setParamsByID`, a role can target either a `Slot` or a `VirtualAlias`.
  * Each engine adapter provides `check_endpoint` (compiled to `checkEndpoint`) and optional `upstream_model_name` (compiled to `useModelName`) so engines that validate upstream `model` fields or expose non-`/health` readiness endpoints work seamlessly behind aliases and roles.
  * The compiler enforces global identifier uniqueness across `slot_id ∪ alias_id ∪ role_id` before writing output.
* **Pre-Flight Config Validation Gate:** Before promoting any generated config—and during router update assessments—Chassis runs `llama-swap -config <path> -validate` against `llama-swap.pending.yaml` as a mandatory gate so malformed router configs can never be activated.
* **Real-Time SSE Event Subscription & Staged Reloads:** Chassis maintains a single persistent SSE subscription to `llama-swap`'s `GET /api/events` endpoint (authenticated via the router API key when enabled), consuming `ProcessStateChange`, `InFlightRequests`, and `ChatCompletionStats` events. If any generation is active, config changes remain staged in `llama-swap.pending.yaml` until idle or explicitly force-applied. Config writes handle OS file-watcher behavior safely (directory-level watch awareness and short retry backoff on Windows file handles).
* **Protocol Capability Routing:** Because `llama-swap` forwards `/v1/messages` (Anthropic Messages API) to native upstreams without translating OpenAI-only servers, each engine adapter declares its supported `protocols` (`openai`, `anthropic`). Quick Connect snippets and client integrations only advertise compatible endpoints per slot.

### Worker Supervisor Shim (`chassis _worker`)

Every `llama-swap` slot entry invokes `chassis _worker --slot <id> --port ${PORT}` as its `cmd`, paired with an OS-appropriate stop contract and raised `unloadTimeout`:

1. **Orphan-Proof Process Containment:**
   * **Linux:** Launches the engine inside a per-slot `systemd --user` transient scope when user systemd/D-Bus is available. In environments without user systemd (headless SSH without `linger`, containers, WSL2), automatically falls back to `setsid` + `PR_SET_PDEATHSIG`, process-group termination (`killpg`), and `/proc` descendant tracking.
   * **Windows:** Launches the engine inside a per-slot Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so daemon crashes or evictions never leak zombie GPU processes.
2. **GPU Pinning & Strict Environment Allowlist:** Constructs the inference engine's environment from an explicit allowlist (`PATH`, `CUDA_DEVICE_ORDER`, `CUDA_VISIBLE_DEVICES`, cache directories, and validated `slot.runtime.extra_env`) rather than inheriting `os.environ` wholesale, ensuring control-plane or router secrets never cross into inference workers. Sets `CUDA_VISIBLE_DEVICES=GPU-<uuid>` (comma-separated for multi-GPU slots) wherever supported by the engine—immune to PCIe index re-enumeration—falling back to `CUDA_DEVICE_ORDER=PCI_BUS_ID` + validated ordinal indices only for adapters requiring integer masks.
3. **Ephemeral Config Synthesis:** For engines driven by JSON/TOML config files rather than pure CLI flags (Strata, Basalt, NInfer), `chassis _worker` synthesizes a per-slot config file inside `data/r/<slot_hash>/engine_config.{json,toml}` at launch time (injecting the assigned port, GPU pinning, context limits, and runtime flags) and cleans it up on exit.
4. **Opt-In Linux Sandboxing (`bwrap --unshare-net`) with Two-Sided UDS Bridge:** When enabled on Linux, wraps workers with read-only root binds, wholesale `$HOME` / `config/` / `data/db/` / `$XDG_RUNTIME_DIR` masking, realpath-resolved `sudo`/`su` masking, `--ro-bind` mounts for `CHASSIS_HOME/data/python` and selected model/template/LoRA files, explicit `/dev/nvidia*` binds, and a generously sized `--tmpfs /dev/shm`. Because inference engines listen on TCP loopback rather than Unix sockets, Chassis establishes a **two-sided zero-buffer bridge** over a short-path per-slot socket (`data/r/<8hex>/w.sock`):
   * Host-side `chassis _worker` binds TCP `127.0.0.1:${PORT}` and forwards streams over `w.sock`.
   * Inside the sandbox, a lightweight Python PID-1 stub (`chassis _sandbox-init`, running from the mounted `data/python`) accepts `w.sock` connections, forwards them with `TCP_NODELAY` and zero SSE buffering to the engine listening on sandbox `127.0.0.1:<inner_port>`, and supervises the engine child process.
5. **OS-Specific Graceful Teardown Contract:**
   * **Linux:** `llama-swap` sends `SIGTERM` directly to `chassis _worker`, which forwards termination to the inner scope/process group.
   * **Windows:** Because `llama-swap`'s default stop uses `TerminateProcess` (bypassing Python cleanup handlers), the compiler emits `cmdStop: chassis _worker-stop --slot <id> --port ${PORT}`. `_worker-stop` signals a named Win32 Event (`Local\ChassisWorkerStop_<slot_id>_<port>`)—keyed by slot and port rather than PID so `uv`/Python `.exe` trampoline launchers never cause PID mismatches—triggering clean Job Object teardown inside `chassis _worker`.
6. **Pre-Kill PID Snapshotting & Lazy-Loaded NVML VRAM-Release Barrier:** To keep worker startup latency and resident shim memory minimal, `chassis _worker` lazy-imports `pynvml` only during shutdown. **Before** issuing termination signals, `_worker` snapshots all active descendant host PIDs from the slot's cgroup (`cgroup.procs`), `/proc` tree, or Windows Job Object (`QueryInformationJobObject`). After the engine process tree exits (with a bounded `SIGKILL` / forced-kill fallback), the shim polls `nvmlDeviceGetComputeRunningProcesses` and `nvmlDeviceGetGraphicsRunningProcesses` until every snapshotted PID vanishes from all target GPUs (bounded by a 5–8s failsafe timeout) before returning exit code `0` to `llama-swap`. This eliminates back-to-back model-swap OOM races on both Linux and Windows WDDM.

### Engine Families & Hardware-Predicated Variants

Chassis organizes inference backends into **engine families** with declarative **hardware-predicated variants** implementing a shared `EngineAdapter` interface (validated by a unified adapter contract test suite):

| Engine Family / Variant | OS & Hardware Target | Artifact Formats | Protocols | LoRA Capability | Key Adapter Features & Notes |
| --- | --- | --- | --- | --- | --- |
| **`llama.cpp`** *(Tier-1 reference baseline)* | Linux, Windows — any CUDA GPU | GGUF | `openai`, `anthropic` | `per_request` | Universal GGUF baseline, `-ctk`/`-ctv` KV quant, `--parallel` concurrency, MoE `-ot` CPU offload, disk prompt caching, native Jinja templates |
| **`llama.cpp:llamAmpere`** *(variant)* | Linux, Windows — `sm == 8.6` (Ampere) | GGUF | `openai`, `anthropic` | `per_request` | Card presets, DFlash 2/DSpark/MTP drafters, `--moe-ram-mib`, SJ-KVaRN KV cache, P2P auto-gating, multi-card replica |
| **`llama.cpp:custom`** *(user variant)* | Linux, Windows — user-defined | GGUF | `openai`, `anthropic` | `per_request` | Drop-in support for `ik_llama.cpp` or local custom builds via declarative flag overrides |
| **`Strata` family** (`Strata`, `PolyStrata`, `pancake-strata`, `UnbiasedStrata`, custom forks) | Linux, Windows — NVIDIA RTX 20 series+ | Strata packs, GGUF | `openai`, `anthropic` | `static_slot_only` *(where supported)* | JSON config synthesis; MoE VRAM + RAM + disk tiering, long-context KV streaming, optional `tail-skip` explicitly tracked under `quality_shortcuts` |
| **`Strata:Basalt`** *(Blackwell variant)* | Linux, Windows — RTX 50 series (`sm_120`) | `.basalt` (NVFP4) | `openai`, `anthropic` | `none` | Strict v0.10.0 flat JSON config (`basalt serve --config`), `basalt doctor` + CUDA 13 `cuBLAS` check, `int8`/`fp8`/`nvfp4`/`k8v4`/`k8v5` KV cache, DFlash 2/MTP speculative decoding, thinking-loop guard |
| **`Strata:Basalt-Ampere`** *(Ampere variant)* | Linux, Windows — RTX 30 series / A100 (`sm_86`, `sm_80`) | `.basalt` | `openai`, `anthropic` | `none` | `dunkman/Basalt-Ampere` (`v0.10.0-ampere.2` verified); shares strict v0.10.0 flat JSON schema, GGUF-converted packs, NVFP4 via FP16-MMA, MXFP8/MXFP4 MoE experts, `k8v4`/`k8v5` KV |
| **`NInfer` family** (`NInfer` official + community forks) | Linux (official: `sm_120a` RTX 5090 / `sm_121a` DGX Spark); community forks for Windows / additional SM archs | `.ninfer` v3 (+ GGUF on select forks) | `openai`, `anthropic` | `none` | TOML config synthesis (`ninfer-serve`), CUDA Graph decode, NVFP4/FP8/INT8 KV cache, MTP/DFlash2 speculative decoding, shared-prefix caching, optional `ninfer-perplexity` hook |
| **`ExLlamaV3` (`TabbyAPI`)** | Linux, Windows — CUDA 12/13 GPUs | EXL3 | `openai` | `stateful_exclusive` / `static_slot_only` | EXL3 quantization, 2–8 bit KV quant, tensor/layer split, CPU MoE expert arena, PEFT LoRAs, Jinja templates, `useModelName` mapping |
| **`vLLM`** *(core `vllm:baseline`)* | Linux — NVIDIA `sm_80+`, CUDA 12.1+ (`uv_venv`, Python 3.12, `vllm>=0.8.0`) | `safetensors` (BF16, FP16, FP8 `sm_89+`, AWQ, GPTQ, MARLIN, NVFP4/MXFP4 `sm_120+`, `COMPRESSED_TENSORS`) | `openai` | `per_request` (`model_name` routing, PEFT) | `python_module` (`vllm.entrypoints.openai.api_server`), `/health` check (120s timeout), `shm_mib: 4096`, `NCCL_P2P_DISABLE=1` when P2P unavailable, tuning knobs (`gpu_memory_utilization`, `enable_prefix_caching`, `kv_cache_dtype`) |

* **Engine Diagnostics Integration:** Where an engine provides a native diagnostic binary (e.g., `basalt doctor` verifying GPU, driver, and CUDA 13 `cuBLAS` availability), the adapter exposes a `doctor()` hook invoked during `chassis init` and `chassis update assess`.
* **Explicit Quality-Shortcut Tracking:** High-speed inference engines increasingly expose optional speed-vs-quality trade-offs (such as Strata's optional `tail-skip`, aggressive NVFP4/int8 quantization, or thinking-loop cutoffs). Every adapter reports active non-default quality shortcuts explicitly into `Slot` metadata, the Performance Matrix, and Chariot's Provenance Snapshot so speed comparisons remain transparent and apples-to-apples.

### Hardware Layer, Power Control & Crash Recovery

* **Normalized N-GPU Telemetry:** `pynvml` polls per-GPU VRAM, BAR1, core temp, fan %, power draw/limit, clocks, PCIe gen/width, and NVML throttle bitmasks at 1 Hz. SQLite stores telemetry and benchmark metrics in normalized child tables (`telemetry_gpu_samples`, `benchmark_gpu_metrics`) keyed by `gpu_uuid` and normalized `pci_bus_id` (`0000:01:00.0`), with automatic 1-minute rollups beyond 48 hours.
* **P2P Auto-Gating:** Probes PCIe topology and BAR1 P2P status on boot; if P2P is unavailable or drops after a kernel/driver update, adapters automatically inject safe fallback flags so multi-GPU slots never hang.
* **Opt-In Power Limiting (Zero-Sudo Default):** Read-only wattage, thermal, and `tok/s per Watt` telemetry works out of the box with zero elevation on both OSes. On Linux, users may opt into installing a root-owned, SHA-256-pinned `chassis-priv-helper` (`/usr/local/libexec/chassis-priv-helper` + `/etc/sudoers.d/chassis`) permitting only clamped `set-power <pci_id> <watts>` within NVML hardware bounds and a combined-rig PSU cap. The `PowerController` backend interface is OS-agnostic for future Windows elevated service support.
* **Crash Recovery & Hardware Drift Semantics:**
  * `config/recovery_journal.json` records baseline GPU power limits, active `llama-swap` model pauses, temporary `auth.yaml` lease overrides, and active plugin leases prior to mutation. On daemon startup, Chassis replays the journal to restore interrupted wattage caps, resume paused slots, restore `auth.yaml`, and clear orphaned leases.
  * On every boot, Chassis compares the live hardware probe against `config/hardware.json`. If a GPU is added/removed, PCI Bus IDs shift, or the NVIDIA driver version changes, affected slots are flagged `needs_recalibration` (and compiled with conservative fallback capacity budgets) rather than silently launching with stale device IDs or memory assumptions.

---

## 4. Animated Terminal Setup Wizard (`chassis init`)

Built with **Textual / Rich** for crisp cross-platform rendering on Linux terminals and Windows Terminal, `chassis init` turns initial setup into a responsive, tactile experience—while providing `--no-anim`, `--plain` (auto-enabled on `NO_COLOR` or non-TTY pipes), and `--non-interactive --config <yaml>` for headless scripts and coding agents:

1. **Animated Rig-Assembly Boot & Hardware Scan:** Displays a brief, snappy ASCII/braille Chassis frame assembly animation **concurrently** while `pynvml`, PCIe/P2P, CUDA, and host RAM probes execute in the background (zero artificial wait time). As each GPU resolves, it snaps into a live **Hardware Bay Card** showing GPU model, SM architecture, VRAM gauge, Display vs. Headless badge, power range, and an animated P2P bridge indicator between linked cards. Saves `config/hardware.json`.
2. **Workspace & Zero-Copy Model Roots:** Selects `CHASSIS_HOME` and optionally registers existing local directories of GGUF / `.basalt` / `.ninfer` / EXL3 weights.
3. **Architecture-Filtered Engine Selection & Doctor Checks:** Highlights engine families and variants matched to the detected OS and GPU SM generation (e.g., surfacing `Basalt` / `NInfer` on Blackwell `sm_120`, `llamAmpere` on Ampere `sm_86`, and `llama.cpp` + `Strata` universally), downloads pinned binaries or provisions confined `uv` venvs, and automatically runs any available engine `doctor` checks with clear remediation hints.
4. **VRAM-Tiered Starter Models with Live Fit Meter:** Filters a versioned, refreshable `starter_models.json` catalog to the machine's actual usable VRAM + RAM (8 GB, 12–16 GB, 24 GB, 32 GB, 48 GB+ tiers), always pinning **"Skip / Use Existing Local Models"** as option #1. As the user arrows through candidate models or engines, an interactive **segmented VRAM + Host RAM bar** updates live to show projected fit and MoE expert tiering.
5. **Opt-In Sandboxing (Linux):** Explains isolation trade-offs and lets Linux users opt into `bwrap --unshare-net` worker sandboxing; defaults to direct systemd-scope / Job Object execution otherwise.
6. **Opt-In Power Limiting:** Explains zero-elevation telemetry vs. opt-in wattage tuning and guides installation of the Linux privileged helper if desired.
7. **Networking & Security:** Defaults Web UI (`:8420`) and Inference API (`:8080`) strictly to `127.0.0.1`, with guided opt-in for LAN API exposure (+ auto-generated `auth.yaml` Bearer key) and private **Tailscale Serve HTTPS** (`:443 → :8420`, `:8443 → :8080`).
8. **Optional Quick-Start Smoke Test with Live Tachometer:** Offers a 1–2 minute `quick` benchmark on the first slot featuring a live terminal tok/s tachometer, sparkline, and thermal bar, calibrating its initial `llama-swap` capacity budget automatically.

---

## 5. Context & Speed Tuning, Auto-Probes & Performance Matrix

### Race-Free Execution Isolation for Benchmarks, Probes & Canaries

Tuning sweeps, auto-probes, and engine update canaries never mutate the live `llama-swap.yaml`. Chassis acquires an internal exclusive **daemon lease**, pauses conflicting slots (or the router globally) via `llama-swap`'s **`POST /api/models/pause/:slot_id` / `POST /api/models/pause`** API—journaled in `config/recovery_journal.json` so incoming client requests on `:8080` cannot reload a model onto target GPUs mid-sweep—and spawns ephemeral `chassis _worker` instances directly on private ephemeral loopback ports. On completion or failure, a `finally` block tears down ephemeral workers and calls `POST /api/models/resume`.

### v1.0 Tuning Scope

Chassis optimizes the primary local-serving trade-off: **maximizing prefill and decode speed at realistic filled context sizes**, while keeping **KV cache quantization** (`f16`, `q8_0`, `int8`, `fp8`, `q4_0`, asymmetric `K/V` pairs, or a candidate grid), **slot concurrency (`parallel`)**, and **`offload_strategy`** (`vram_only`, `moe_ram_offload`, or `tiered_ssd_offload` for Strata-family engines) explicitly under user control:

* **Mode A — Target Context → Max Speed:** User locks a target `n_ctx` (e.g., `32768`, `65536`, `131072`), `parallel`, KV quant preference, and offload strategy. Chassis sweeps runtime levers (engine family/variant, flash attention, batch/ubatch sizes, split mode, speculative drafter/MTP/DFlash2, MoE RAM budget) and ranks configs by decode tok/s, prefill tok/s, or a weighted coding vs. chat score.
* **Mode B — Speed Floor → Context Sweet Spot:** User sets a minimum throughput floor (e.g., *"keep decode ≥ 85% of short-context speed"* or *"zero KV spillover to host RAM"*). Chassis steps across context tiers (`8K → 16K → 32K → 64K → 128K+`) at real prompt fill and identifies the largest context window before the speed cliff hits.

### Deterministic Auto-Probes & Capacity Calibration

* **Analytically Seeded Max-Context & Peak-Memory Finder:** Chassis parses artifact headers (`n_layer`, `n_head_kv`, `head_dim`, weight bytes, KV bits) combined with `slot.runtime.parallel` to compute an analytical `n_ctx` estimate, jumps straight to ~85% of that target, and refines empirically in 2–3 steps. To defeat silent Windows WDDM sysmem fallback (where allocations spill to RAM instead of throwing OOM), the upper bound triggers on **any** of:
  1. Engine OOM / non-zero exit.
  2. `pynvml` process VRAM crossing the target GPU pool ceiling.
  3. Post-prefill anonymous host RSS delta exceeding KV-spill tolerance (distinguishing intentional startup MoE expert RAM and file-backed mmap weight pages from accidental KV spillover, while recording engine load flags such as `--no-mmap` / `--load-mode`).
  4. A sudden decode throughput cliff (>35–40% drop vs. the prior context step).
* **Explicit Clamped Capacity Formula:** Calibration stores both `observed_peak_mib` (true post-prefill peak VRAM per GPU and peak host memory footprint including locked/active MoE RAM) and the final already-margined `calibrated_capacities_mib` emitted to `llama-swap`:

$$\text{calibrated\_mib} = \min\Big(\text{observed\_peak\_mib} + \max\big(512,\; \text{round}(\text{observed\_peak\_mib} \times \tfrac{\text{margin\_pct}}{100})\big),\; \text{pool\_capacity\_mib}\Big)$$

If remaining headroom ($\text{pool\_capacity\_mib} - \text{observed\_peak\_mib}$) falls below `512` MiB, Chassis surfaces a tight-headroom warning while keeping the slot schedulable. Storing `observed_peak_mib` separately lets Dynamic VRAM Drift alerts distinguish normal margin headroom from genuine peak overruns.
* **Context Fill-Curve Probe:** Measures prefill and decode throughput at `10%`, `50%`, and `85%` prompt fill for a locked `n_ctx` to expose true long-context attention/dequant degradation.

### Declarative Benchmark Profiles (`quick`, `reasonable`, `exhaustive`)

Defined as user-editable YAML/TOML configs in `config/bench_profiles/`, checkpointed per trial to SQLite so OOMs, thermal trips, or `Ctrl+C` resume cleanly:

| Preset | Est. Runtime | Scope & Measurements | Primary Use |
| --- | --- | --- | --- |
| **`quick`** | 1–3 min | 1–2 context points (`2K` + target `n_ctx` at 50% fill), short warmup, 1 pass, `c=1` | Wizard smoke test, new model verification, post-update canary gate |
| **`reasonable`** *(default)* | 8–15 min | 3–4 context points + cold TTFT, 15–30s warmup, 2 passes (median), `c=1` (+ optional `c=4`), user KV quant + core flag matrix | Day-to-day slot tuning and capacity calibration |
| **`exhaustive`** | 30–90+ min | Full context ladder (`4K → max`) + cold TTFT & prefix-cache restore, 45–60s thermal soak, 3 passes (median + p95), `c=1, 2, 4`, full grid + optional power sweep | Multi-engine hardware bake-offs and shareable matrix sheets |

### Benchmarking Rigor & Cross-Engine Metric Normalization

* **Cache-Busting & Non-Repetitive Corpus:** Every Cold Prefill trial prepends a unique random nonce so server-side prefix caches never inflate Pass 2/3 numbers. Prefix-Cache Restore is measured as an explicit separate phase. Prompts draw from a bundled deterministic, non-repetitive mixed code + prose corpus so speculative decoding and sparse KV caches are never artificially inflated by repeating tokens.
* **Output-Sanity Gate:** Every winning candidate and update canary runs a 1-second deterministic check (structured JSON output, short factual QA, and n-gram repetition-loop detection) so broken KV quants, aggressive shortcuts, or bad templates outputting high-speed gibberish are automatically flagged or rejected.
* **Normalized Metrics (Thinking-Model Safe):** Every SQLite benchmark row and exported report records **both**:
  * **Client-Observed SSE Metrics** *(strictly comparable across all engines, defining $t_{\text{first\_token}}$ as the timestamp of the first non-empty `content` **or** `reasoning_content` SSE delta so thinking models never misreport chain-of-thought duration as TTFT)*:
    * `client_ttft_ms` $= (t_{\text{first\_token}} - t_{\text{request\_sent}}) \times 1000$
    * `client_effective_prefill_tps` $= \frac{N_{\text{prompt}}}{\max(10^{-6},\; t_{\text{first\_token}} - t_{\text{request\_sent}})}$
    * `client_decode_tps` $= \frac{N_{\text{gen}} - 1}{\max(10^{-6},\; t_{\text{last\_token}} - t_{\text{first\_token}})}$
    * `client_wall_tps` $= \frac{N_{\text{gen}}}{\max(10^{-6},\; t_{\text{last\_token}} - t_{\text{request\_sent}})}$
  * **Engine-Reported Timings** *(optional, recorded when exposed, e.g., `llama-server` / `ninfer-serve` `timings`)*: `engine_prefill_tps`, `engine_decode_tps`, `engine_prompt_eval_ms`.
  * **Efficiency & Thermal Telemetry:** Per-GPU peak VRAM, host peak RAM (startup RSS + file-backed footprint vs. post-prefill delta), start/peak core temps, NVML throttle flags, active power limit (W), and `tok/s per Watt`.
* **Optional Power Sweeps:** When a `PowerController` is enabled, benchmark profiles accept a `power_limits_w` array (e.g., `[200, 250, 300]`), logging baseline wattage to `recovery_journal.json`, restoring it automatically in a `finally` block, and highlighting the Pareto "knee of the curve" for 1-click promotion.

### Spreadsheet-Style Performance Matrix & Frictionless Sharing

Rather than a gamified leaderboard, Chassis centers performance exploration and sharing around an open, **spreadsheet-format Performance Matrix**:

* **Flat, Tidy Row Schema (CSV / TSV / JSONL):** Every trial maps cleanly to a privacy-scrubbed flat row (stripping usernames, hostnames, file paths, IPs, secrets, and prompt text):
  `GPU(s) | VRAM (GiB) | System RAM (GiB) | PCIe/P2P | OS & Driver | Model (Repo + SHA) | Quant | Engine & Variant | Version | Offload Mode | Quality Shortcuts | Context (n_ctx) | Parallel | Prompt Fill | KV Quant | Power Cap (W) | Cold TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (MiB) | Peak RAM (MiB) | tok/s/W | Sanity Pass`
* **Interactive Data Grid Inside Chassis:** A fast spreadsheet grid (`@tanstack/react-table`) in the Web UI with multi-column sorting, instant pill filters (GPU, model, engine, context, KV quant, offload mode), and inline delta highlighting. Users browse their local SQLite runs and can **load external/community CSV, TSV, or JSONL sheets side by side** to compare their rig directly against other hardware setups.
* **1-Click Export & Import Workflows (`chassis bench share`):**
  1. **Copy Row(s) as TSV:** Pastes cleanly into Google Sheets, Excel, or Notion with zero reformatting.
  2. **Export Filtered CSV / JSONL / Markdown Table:** Drop clean filtered comparisons into forums, Discord, or shared community spreadsheets.
  3. **Import Row as Local Recipe (`.chassis-recipe.json`):** Click any row (local or from an imported community sheet) to pre-fill a Chassis slot or benchmark trial with that exact engine variant, KV quant, and flag set mapped onto your local model artifact.

---

## 6. Custom Chat Templates & LoRA Management

### Versioned Chat Template Registry (`data/templates/`)

Allows dropping in community template fixes (e.g., `froggeric/Qwen-Fixed-Chat-Templates`) without modifying model weights on disk:

* **Import & Pinning:** Pulls from Hugging Face (`chassis template import <repo>`) or local `.jinja` files, storing metadata and SHA-256 checksums.
* **Pre-Flight Dialect Validation:** Dry-runs imported templates against a standard fixture (system prompt + multi-turn history + tool call) to catch `minja` vs. Python `jinja2` incompatibilities before launch, and automatically adds `--ro-bind` mounts when Linux sandboxing is active.
* **Server-Side Enforcement via `setParamsByID`:** Maps slot template files natively per engine, while applying default or virtual-alias `chat_template_kwargs` (`enable_thinking`, `preserve_thinking`, `reasoning_effort`) and `strip_params` via `llama-swap` filters so external clients cannot silently drop or overwrite them.

### Typed LoRA Registry (`data/loras/`)

Supports harness-specific tuning adapters and writing-style LoRAs cleanly across engines:

* **Header-Parsed Compatibility:** Inspects GGUF KV fields or PEFT `adapter_config.json` on import to tag format, rank, base model architecture, and SHA-256—filtering incompatible adapters out of the slot picker automatically.
* **Capability-Driven Routing (Zero Middle Proxies):**
  * **`per_request` (`llama.cpp` family):** Launches with `--lora-init-without-apply` and exposes virtual LoRA aliases via `llama-swap`'s stateless `setParamsByID` (`lora: [{"id": 0, "scale": 1.0}]`). Completely race-free under concurrent multi-client traffic (benchmark metadata explicitly records that mixed-LoRA concurrent requests do not batch together).
  * **`stateful_exclusive` / `static_slot_only` (`ExLlamaV3` / `Strata`):** Enforces engine constraints cleanly (such as layer-split requirements for multi-GPU LoRA stacking or static slot bindings).

---

## 7. Agent-Ready Upstream Update & Assessment Protocol

Chassis pairs a structured **`UPDATE_GUIDE.md`** (written for both human maintainers and coding agents) with a deterministic **`chassis update assess <component>`** harness:

1. **Fetch & Staged Download:** Pulls upstream release notes for `llama-swap` or an engine variant and downloads/verifies the candidate binary into `data/bin/pkg/<component>/<candidate_version>/` without touching `upstream.lock.json` or live slots.
2. **Contract, Schema & CLI Flag Diff:** Runs `--help` / `doctor` checks on staged engine binaries (and `llama-swap -config <tmp_yaml> -validate` on staged router binaries), diffing available flags and JSON/TOML schema keys against Chassis's adapter outputs—immediately surfacing renamed, deprecated, or removed options.
3. **Automated Canary & Regression Gate:**
   * **Engine updates:** Acquires a daemon lease, pauses conflicting router slots, and boots an ephemeral `chassis _worker` canary running health checks, OpenAI + Anthropic SSE streaming (where supported), custom chat template rendering, prompt-cache flush/restore, the 1-second output-sanity check, and a `quick` benchmark diffed against the active version's SQLite baseline.
   * **Router updates (`llama-swap`) & contract checks:** Spawns an **ephemeral staged `llama-swap` process** on a free loopback port with a temporary generated YAML to verify `authFile` auth, `pause`/`resume`, `profiles` (`RoleAlias` resolution + `PUT /api/profiles/active`), `/api/events` SSE streaming, `includeAliasesInList` `/v1/models` visibility, `useModelName`, `stripParams`, and `setParamsByID` payload injection end-to-end.
4. **Structured Report, Atomic Promotion & Instant Rollback:** Emits a JSON/Markdown pass/warn/fail assessment report. `chassis update promote` atomically updates `upstream.lock.json` and recompiles `llama-swap.yaml` (restarting the sibling `llama-swap` service only when promoting `llama-swap` itself); `chassis update rollback` reverts to `previous_version` in one command.

---

## 8. Lightweight Web UI, Security & Plugin Ecosystem

### Lightweight, User-First Web SPA (+ PWA)

Built with **React 19 + TypeScript + Tailwind v4 + Lucide** (zero heavy component libraries or bloated chart bundles), served statically by FastAPI (`127.0.0.1:8420`) with a PWA manifest so local desktop and remote Tailscale views stay identical and snappy:

* **"Precision Instrument" Aesthetic:**
  * Strict `font-variant-numeric: tabular-nums` across every live readout (tok/s, MiB, °C, W) so 1 Hz updates never jitter horizontally.
  * Clean surface hierarchy with subtle elevation, hairline borders, micro-sparklines embedded directly in compact N-GPU header pills, full **Light + Dark** modes alongside curated classic developer themes (**Catppuccin**, **Tokyo Night**, **Nord**, etc.), restrained accent palettes, and configurable muted color accents to distinguish model families/types.
* **Adaptive Layout & Zero-Friction Controls:**
  * **Dockable / Slide-Over Serving Drawer:** Pinnable on ultrawide monitors and cleanly tucked into an active-model status pill on laptops—so wide Performance Matrix spreadsheets and telemetry views always have full breathing room.
  * **Command Palette (`Ctrl/Cmd+K`):** Instant keyboard access to switch slots, toggle VirtualAliases, reassign RoleAliases, open Quick Test, switch Rig Operating Modes, or jump to any tab/plugin.
  * **Live Memory Budget Simulator:** Inside the Slot Configure drawer, adjusting `n_ctx`, `parallel`, KV quant, or MoE RAM offload updates a live segmented VRAM + Host RAM bar before saving.
* **Six Intuitive Core Tabs (+ Dynamic Plugin Rail):**
  1. **Launchpad** *(default)* — Starred & role-grouped Launch Config cards with live VRAM + Host RAM fit bars, active engine/template/LoRA/shortcut badges, Role assignment pills, inline Quick Test & Modify Inspector drawer, and protocol-aware Quick Connect snippets.
  2. **Models** — `ModelFamily` browser grouping sibling quantizations/formats, family-level `mmproj`/vision/audio/drafter companion attachment, zero-copy external root management, and the **In-App Hugging Face Browser & Xet Fast Downloader** (with optional `HF_TOKEN`).
  3. **Engines** — Installed & hardware-matched engine adapters + `llama-swap` router status, native `doctor` checks, staged candidate assessment (`Assess Candidate` diff reports), 1-click promote/rollback, and head-to-head relative rig performance summaries.
  4. **Benchmarks** — Active-run progress & cancel controls plus the spreadsheet-style Performance Matrix (local runs + optional imported community CSV/JSONL sheets), expandable trial/thermal details, sweep launcher, and 1-click "Copy TSV" / "Export CSV".
  5. **Rig** — Live N-GPU instrument cards, PCIe/ReBAR/P2P topology view, Host RAM/swap pressure, Named Rig Operating Modes (*Daily Driver*, *Max Throughput*, *Eval Mode* backed by `llama-swap` profiles), optional power profile controls, and live `/logs/stream` tailer.
  6. **Settings** — Roles & color schema, Networking (Local / LAN with Bearer + WebSocket subprotocol auth / Tailscale Serve), security/sandbox & `EgressWatchdog` events, Dynamic Hardware Drift alerts (with 1-click per-slot Recalibrate), and UI theme personalization.

### Security Model & Isolation Boundaries

* **Control Plane & Auth Hardening:** Localhost-only default binding, strict `Host` header and CSRF `Origin` validation, and Tailscale identity + Bearer token authentication for remote access.
* **Zero-Leakage Secret Storage:**
  * Inference router keys live exclusively in `llama-swap`'s `authFile` (`config/auth.yaml`, `chmod 0600`, storing `sha256:` hashed keys and hot-reloaded without unloading models)—never placed in `llama-swap`'s process environment.
  * Control-plane secrets (`HF_TOKEN`, admin tokens) live in `config/secrets.env` (`chmod 0600`), never mounted into sandboxes and excluded by `chassis _worker`'s strict environment allowlist.
* **Clear Network-Isolation Split:**
  * Workers inside opt-in Linux `bwrap --unshare-net` have **zero** network egress at the kernel namespace level and do not use a proxy.
  * `EgressWatchdog` (local logging HTTP/HTTPS proxy + domain allowlist/audit log) specifically governs components that *require* mediated outbound access—model/template downloads, networked plugins, or ComfyUI custom-node installs.

### Tab-Based Plugin Architecture & Exclusive Lease Semantics

Plugins register directly into Chassis's navigation rail via `plugin.json` without rebuilding the core frontend:

* **Manifest & Scoped Permissions:** Each `plugin.json` declares plugin ID, tab label/icon/route, required Chassis API version, optional managed command or local URL, UI mount mode, and an explicit **`permissions` list** (e.g., `slots:read`, `roles:write`, `leases:write`, `provenance:read`, `telemetry:stream`). Chassis issues a scoped per-plugin Bearer token restricted strictly to declared permissions.
* **Safe UI Mounting:** First-party plugins mount via Chassis's proxy (`/plugins/<id>/`) with scoped token injection (inheriting Tailscale HTTPS and theme CSS variables automatically), while third-party or untrusted plugin UIs render inside sandboxed iframes/isolated origins so plugin JS can never escalate to Chassis's control-plane or power-helper APIs.
* **Concrete Evaluation Lease Modes (`POST /api/v1/leases`):**
  * **`router_exclusive`:** Pauses all non-leased slots sharing overlapping GPU/RAM pools (`POST /api/models/pause/:slot_id`), protects the leased slot from idle eviction during long harness grading pauses (via active TTL-keepalive or `Eval Mode` `ttl: 0` staging), optionally hot-reloads `config/auth.yaml` (zero VRAM reload) to restrict `:8080` exclusively to the lessee's scoped Bearer key for the lease duration, and locks the rig power profile.
  * **`ephemeral_worker`:** Pauses all conflicting slots on target pools and spawns a dedicated, private `chassis _worker` on an ephemeral loopback port exclusively for the lessee, returning its private endpoint URL.
  * All lease actions (pauses, `auth.yaml` restriction, power cap lock) are journaled in `config/recovery_journal.json` and automatically reverted upon lease release, TTL expiry, or daemon restart.

| Planned Plugin | Role | Chassis & Router Integration |
| --- | --- | --- |
| **Chariot** | Exhaustive quality benchmarking across **model × harness × skills × system prompts × template × LoRA × engine shortcuts** | `POST /api/v1/leases` (`router_exclusive` or `ephemeral_worker` eval lock); `GET /api/v1/provenance/<id>` (resolving `RoleAlias → VirtualAlias → Slot → Artifact` into an immutable SHA-256 snapshot of weights, template, LoRAs, engine commit, flags, active `quality_shortcuts`, driver, and hardware); stateless `VirtualAlias` switching |
| **Canary** | Custom power-user chat interface | Live slot, `VirtualAlias`, and `RoleAlias` discovery; Quick Switch API; active chat-template metadata (for dynamic thinking/reasoning toggles); LoRA alias selection; live token/VRAM telemetry stream |
| **ComfyUI** | Concurrent image/media generation alongside LLMs | Shared `llama-swap` GPU capacity pool registration wired into `llama-swap`'s native `/comfyui/` (`comfyui_auto`) handler with `compat.ignoreWebsockets: true` and idle-path exclusions (`/ws`, `/api/jobs`) so open browser tabs never block GPU eviction; `EgressWatchdog` toggle for custom-node installs |

---

## 9. Canonical Configuration, Schema & API Reference

### `config/upstream.lock.json`

No OS filesystem symlinks are used; Chassis resolves executable paths directly from `active_version` and `versions[v].binary_relpath`.

```json
{
  "schema_version": 1,
  "components": {
    "llama-swap": {
      "repo": "mostlygeek/llama-swap",
      "active_version": "v284",
      "previous_version": "v281",
      "versions": {
        "v284": {
          "platform": "linux-amd64",
          "asset": "llama-swap_284_linux_amd64.tar.gz",
          "url": "https://github.com/mostlygeek/llama-swap/releases/download/v284/llama-swap_284_linux_amd64.tar.gz",
          "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "install_dir": "data/bin/pkg/llama-swap/v284",
          "binary_relpath": "llama-swap"
        }
      }
    },
    "strata:basalt": {
      "family": "strata",
      "requires": { "sm": ["12.0"] },
      "active_version": "v0.9.2",
      "previous_version": null,
      "versions": {
        "v0.9.2": {
          "platform": "linux-amd64-cu13",
          "asset": "basalt-v0.9.2-linux-x86_64.tar.gz",
          "url": "https://github.com/jesdga95/basalt/releases/download/v0.9.2/basalt-v0.9.2-linux-x86_64.tar.gz",
          "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
          "install_dir": "data/bin/pkg/basalt/v0.9.2",
          "binary_relpath": "bin/basalt"
        }
      }
    }
  }
}
```

### Canonical `Slot` & `VirtualAlias` Schema (`config/slots.d/<slot_id>.yaml`)

One YAML file per slot ensures atomic per-slot updates and clean diffs. All memory values use **MiB** integers; all GPU references pair normalized **PCI Bus IDs** (`0000:01:00.0`) with **GPU UUIDs**. `calibrated_capacities_mib` stores the **final, already-margined and pool-clamped budget** emitted directly into `llama-swap.yaml`.

```yaml
schema_version: 1
slot_id: qwen4-35b-a3b-gpu1
enabled: true
status: ready # ready | uncalibrated | needs_recalibration | disabled
artifact_id: "sha256:9f86d081884c7d65"
engine_component: "llama.cpp:llamAmpere"
protocols: ["openai", "anthropic"]
sandbox_profile: direct # direct | linux_bwrap_offline

scheduling:
  evict_cost: 10 # higher cost stays resident longer under capacity pressure
  ttl_seconds: 900 # 0 disables idle auto-unload
  preload: false # maps to llama-swap hooks.on_startup.preload

placement:
  gpus:
    - pool: gpu1
      pci_bus_id: "0000:0a:00.0"
      gpu_uuid: "GPU-11111111-2222-3333-4444-555555555555"
  offload_strategy: moe_ram_offload # vram_only | moe_ram_offload | tiered_ssd_offload
  calibration_margin_pct: 12
  observed_peak_mib:
    gpu1: 20480
    ram: 9120
  calibrated_capacities_mib: # already margined & clamped to pool ceiling
    gpu1: 22938
    ram: 10214

runtime:
  n_ctx: 65536
  parallel: 1 # concurrent inference slots (--parallel); factored into analytical KV sizing
  kv_quant: { k: "q8_0", v: "q8_0" }
  chat_template_id: "froggeric-qwen-v22.5"
  quality_shortcuts: [] # e.g., ["tail_skip", "thinking_loop_guard"]
  strip_params: [] # compiled to llama-swap filters.stripParams
  loaded_loras:
    - id: 0
      lora_id: "qwen-coding-harness-v2"
      default_scale: 0.0 # loaded via --lora-init-without-apply
  extra_args: ["--flash-attn", "on"]
  engine_config_overrides: {} # synthesized into JSON/TOML for Strata/Basalt/NInfer
  extra_env: {}

virtual_aliases: # parameterized entries compile solely to filters.setParamsByID
  - alias_id: "qwen4-35b:thinking"
    strip_params: ["top_p"]
    set_params:
      chat_template_kwargs: { enable_thinking: true, preserve_thinking: true }
  - alias_id: "qwen4-35b:coding"
    set_params:
      chat_template_kwargs: { enable_thinking: true }
      lora: [{ id: 0, scale: 0.85 }]
```

### Canonical `RoleAlias` & Rig Operating Modes Schema (`config/roles.yaml`)

Compiles directly into `llama-swap`'s `profiles` and `hooks.on_startup.profile`. Role targets may reference either a `slot_id` or a `VirtualAlias` `alias_id`.

```yaml
schema_version: 1
active_mode: daily_driver
modes:
  daily_driver:
    label: "Daily Driver"
    power_profile: balanced # optional PowerController preset
    roles:
      default: "qwen4-35b:thinking"
      coder: "qwen4-35b:coding"
      creative: "qwen4-35b:thinking"
      fast: "qwen4-9b-gpu0"
  max_throughput:
    label: "Max Throughput"
    power_profile: max
    roles:
      default: "qwen4-35b:coding"
      coder: "qwen4-35b:coding"
      fast: "qwen4-9b-gpu0"
  eval_mode:
    label: "Eval Mode"
    power_profile: locked_eval
    disable_ttl_eviction: true
    roles:
      default: "qwen4-35b:thinking"
```

### Plugin Manifest Schema (`plugin.json`)

```json
{
  "schema_version": 1,
  "id": "chariot",
  "name": "Chariot",
  "version": "1.0.0",
  "chassis_api_range": ">=1.0.0 <2.0.0",
  "ui": {
    "tab_label": "Chariot",
    "icon": "trophy",
    "route": "/plugins/chariot/",
    "mount_mode": "proxy_first_party"
  },
  "runtime": {
    "upstream_url": "http://127.0.0.1:8431",
    "managed_cmd": null
  },
  "permissions": [
    "slots:read",
    "roles:read",
    "leases:write",
    "provenance:read",
    "telemetry:stream"
  ]
}
```
*(Note: `runtime.managed_cmd` is reserved in the manifest schema for future managed plugin process spawning; in v1.0, Chassis proxies to plugins running at `runtime.upstream_url`.)*

### Core SQLite WAL Store (`data/db/chassis.sqlite`)

Managed via versioned forward migrations:
* `telemetry_host_samples` & `telemetry_gpu_samples` (+ `telemetry_*_1m_rollups` beyond 48 hours): 1 Hz host RAM/swap and normalized per-GPU (`gpu_uuid`, `pci_bus_id`) VRAM, BAR1, clocks, temps, fan %, watts, power limit, PCIe link, and throttle bitmasks.
* `benchmark_runs`, `benchmark_trials`, `benchmark_gpu_metrics`: Checkpointed sweep state, client SSE + engine-reported timings, sanity-gate results, power caps, quality shortcuts, and per-GPU peak VRAM/thermals.
* `audit_events`: Config promotions, staged reloads, engine/router updates, power-cap changes, lease lifecycle transitions, and `EgressWatchdog` domain allow/deny logs.

### Core Control Plane API Surface (`/api/v1/*`)

* **Hardware & Telemetry:** `GET /api/v1/hardware`, `POST /api/v1/hardware/rescan`, `WS /api/v1/stream` (multiplexed 1 Hz telemetry + `llama-swap` `/api/events` state updates), `POST /api/v1/power/apply`.
* **Slots, Roles & Router:** `GET/POST/PUT/DELETE /api/v1/slots`, `POST /api/v1/slots/{slot_id}/recalibrate`, `GET/PUT /api/v1/roles`, `POST /api/v1/modes/{mode_id}/activate`, `POST /api/v1/router/apply` (validates and promotes `llama-swap.pending.yaml`).
* **Benchmarks & Matrix:** `POST /api/v1/benchmarks/runs`, `GET /api/v1/benchmarks/runs/{id}`, `POST /api/v1/benchmarks/runs/{id}/cancel`, `GET /api/v1/matrix` (queryable + CSV/TSV/JSONL export), `POST /api/v1/matrix/import`.
* **Library & Updates:** `GET/POST /api/v1/artifacts`, `GET/POST /api/v1/templates`, `GET/POST /api/v1/loras`, `POST /api/v1/downloads/hf`, `POST /api/v1/updates/{component}/assess|promote|rollback`.
* **Ecosystem (Leases, Provenance & Plugins):** `POST/DELETE /api/v1/leases`, `GET /api/v1/provenance/{target_id}` (resolves `RoleAlias → VirtualAlias → Slot → Artifact`), `GET /api/v1/plugins`, `/plugins/{plugin_id}/*`.

---

## 10. Delivery Scope (v1.0 Core vs. v1.1+ Roadmap)

| Capability Area | **v1.0 Core** | **v1.1+ Roadmap** |
| --- | --- | --- |
| **Inference Engines** | Pluggable declarative `EngineAdapter` interface + unified contract test suite: **`llama.cpp` family** (baseline, `llamAmpere`, custom builds), **`vLLM`** (`vllm:baseline` on Linux NVIDIA `sm_80+` via confined `uv` venvs), **`Strata` family** (`Strata`, `PolyStrata`, `Basalt`, `Basalt-Ampere`, custom forks), **`NInfer` family** (official + community forks), and **`ExLlamaV3` (`TabbyAPI`)** | `SGLang`, `KTransformers`; AMD ROCm & Apple Silicon MLX hardware backends |
| **Onboarding & UI** | Animated Textual/Rich terminal wizard (`chassis init`) with live VRAM/RAM fit meter & smoke-test tachometer; lightweight React 19 + Tailwind v4 Web SPA (+ PWA) with `tabular-nums`, Light/Dark + classic developer themes (Catppuccin, Tokyo Night, Nord), `Ctrl/Cmd+K` palette, dockable Serving drawer, live Memory Budget Simulator, and In-App Hugging Face Browser & Resumable Multi-File SHA-256 Downloader (via `EgressWatchdog`) | Optional thin native desktop wrapper (Tauri); custom dashboard layout builder; native `hf_xet` transport |
| **Tuning & Benchmarks** | Pause-isolated ephemeral-worker Mode A/B context & speed tuning, `parallel` concurrency, KV quant + MoE RAM/tier offload, analytically seeded Max-Context/VRAM/RSS probe (with WDDM spillover & mmap accounting), fill-curve probe, `quick`/`reasonable`/`exhaustive` profiles, output-sanity gate | Multi-objective Pareto auto-search across speculative drafters & batch concurrency grids |
| **Performance Matrix & Sharing** | Built-in spreadsheet Performance Matrix (local runs + imported external CSV/TSV/JSONL sheets), 1-click Copy TSV, filtered CSV/Markdown export, `.chassis-recipe.json` export & 1-click "Apply as Slot" | Hosted community spreadsheet repository sync & automated sheet-submission CLI |
| **Routing, Templates & LoRAs** | Decoupled sibling `llama-swap` supervision, `VirtualAlias` (`setParamsByID` + `stripParams`), `RoleAlias` & Named Rig Operating Modes (`profiles`), versioned `.jinja` registry with pre-flight dialect check, typed LoRA registry with header compatibility + stateless `per_request` / static routing | Built-in `chassis lora convert` (PEFT → GGUF conversion helper) |
| **Power & Plugins** | Zero-elevation NVML telemetry everywhere; opt-in Linux `sudoers` power helper; `plugin.json` manifest, scoped permission tokens, `router_exclusive` & `ephemeral_worker` `leases` + `provenance` APIs, proxy mount & sandboxed iframe support for **Chariot**, **Canary**, and **ComfyUI** | Windows elevated power service; third-party plugin discovery index & automated lifecycle installer |
