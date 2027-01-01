# Chassis

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20(NVIDIA)-76B900?logo=nvidia&logoColor=white)](#architecture)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Too many inference engines? Trying to optimize for your hardware? **Chassis** might be right for you!

**Chassis is not another inference engine — it sits *over* your engines.** It's a control plane for **Linux + NVIDIA** and **Windows + NVIDIA** built to organize, benchmark, and tune your inference engines and model quants specifically for your hardware, whether you're running a single GPU or a mixed multi-GPU rig.

---

## Why Chassis?

- **All your engines, one place:** Run `llama.cpp`, `llamAmpere`, `vLLM`, `Strata`, `Basalt`, `NInfer`, `ExLlamaV3`, or your own custom forks side by side — no conflicting Python environments or messy manual setups.
- **Built around your actual hardware:** Automatically detects your GPUs, VRAM, system RAM, PCIe/P2P links, and CUDA setup, then matches engines and model sizes to what your rig can actually run.
- **Real numbers, not guesswork:** Instead of guessing context limits and VRAM budgets, Chassis benchmarks your models on your machine, checks that outputs stay coherent, and saves the real memory footprints straight into your config.
- **Fast, uninterrupted serving:** Your chat and coding apps talk directly to the router (`llama-swap`), so restarting or tweaking the Chassis UI never cuts off a generation or unloads your models.
- **Clean and self-contained:** Binaries, virtual environments, caches, and secrets all stay neatly inside one `CHASSIS_HOME` folder — while letting you point directly at your existing model folders without copying a single gigabyte.

---

## Architecture

```text
  Your Browser / Terminal                  Your Coding & Chat Apps
  (Web UI, CLI, Plugins)                   (OpenCode, Claude Code, Canary, curl, ...)
            │                                            │
            │ Management / Telemetry (:8420)             │ Local API (:8080, OpenAI & Anthropic formats)
            ▼                                            │ (zero-hop — never proxied through daemon)
 ┌───────────────────────────────────────────────────────┼────────────────────────────────────────┐
 │ CHASSIS                                               │                                        │
 │                                                       ▼                                        │
 │  ┌──────────────────────────────────┐  config /  ┌──────────────────────────────────────────┐  │
 │  │ Control Plane (`chassis daemon`) │  Admin API │ Inference Router (`llama-swap`, sibling) │  │
 │  │ • Web SPA, CLI & Tab Plugins     │───────────►│ • GPU/RAM MiB capacity pools             │  │
 │  │ • 1 Hz GPU Telemetry & SQLite    │◄───────────│ • API Roles (flat `roles.yaml`) & Config pins │  │
 │  │ • Benchmarks, Probes & Updates   │ /api/events└────────────────────┬─────────────────────┘  │
 │  └──────────────────────────────────┘                                 │ spawns & stops         │
 │                                                                       ▼                        │
 │                                                  ┌──────────────────────────────────────────┐  │
 │                                                  │ Worker Supervisor (`chassis _worker`)    │  │
 │                                                  │ • Process containment & opt-in sandbox   │  │
 │                                                  │ • NVML VRAM-release barrier              │  │
 │                                                  └────────────────────┬─────────────────────┘  │
 │                                                                       ▼                        │
 │                                                  ┌──────────────────────────────────────────┐  │
 │                                                  │ Inference Engines                        │  │
 │                                                  │ llama.cpp · vLLM · Strata · NInfer · EXL3│  │
 │                                                  └──────────────────────────────────────────┘  │
 └────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Default Supported Engines

| Engine Family / Variant | Target Hardware | Formats | Protocols |
| --- | --- | --- | --- |
| **`llama.cpp:baseline`** | Any NVIDIA GPU (Linux / Windows) | GGUF | OpenAI, Anthropic |
| **`llama.cpp:llamAmpere`** | Ampere `sm_86` (RTX 30-series) | GGUF | OpenAI, Anthropic |
| **`llama.cpp:glimmer-turbo`** | Linux, NVIDIA `sm_80+` (RTX 3090 / Ampere+) | GGUF | OpenAI, Anthropic |
| **`llama.cpp:custom`** | Any (user-supplied drop-in build / custom fork, extends `llama.cpp:baseline`) | GGUF | OpenAI, Anthropic |
| **`strata:PolyStrata`** | NVIDIA RTX 20-series+ (community Strata fork, extends `strata:baseline`) | Strata packs, GGUF | OpenAI, Anthropic |
| **`strata:UnbiasedStrata`** | NVIDIA RTX 20-series+ (community Strata fork, extends `strata:baseline`) | Strata packs, GGUF | OpenAI, Anthropic |
| **`strata:pancake-strata`** | NVIDIA RTX 20-series+ (community Strata fork, extends `strata:baseline`) | Strata packs, GGUF | OpenAI, Anthropic |
| **`vllm:baseline`** | NVIDIA `sm_80+` (Linux, confined `uv` venv) | Safetensors (BF16/FP8/AWQ/GPTQ/NVFP4) | OpenAI |
| **`strata:baseline`** | NVIDIA RTX 20-series+ | Strata packs, GGUF | OpenAI, Anthropic |
| **`strata:basalt`** | Blackwell `sm_120` (CUDA 13 cuBLAS) | `.basalt` (NVFP4) | OpenAI, Anthropic |
| **`strata:basalt-ampere`** | Ampere `sm_80`/`sm_86` | `.basalt` | OpenAI, Anthropic |
| **`ninfer:official`** / **`ninfer:community`** | Blackwell `sm_120`/`sm_121` (Linux) | `.ninfer` | OpenAI, Anthropic |
| **`exllamav3:tabbyapi`** | CUDA 12/13 GPUs (confined `uv` venv) | EXL3 | OpenAI |

> The `llama.cpp:custom` and `strata:*` community-fork rows above are opt-in built-in manifests (`default_on_match: false`, no bundled provisioning) that extend their respective baselines.

> **Want to try another engine or custom fork?** Chassis is specifically designed to make it easy to add and experiment with any engine of your choice — just point your coding agent at Chassis (see [docs/ADD_ENGINE_GUIDE.md](docs/ADD_ENGINE_GUIDE.md)) and have it install and wire up the engine for you. Engines are defined as single-file YAML manifests under `$CHASSIS_HOME/config/engines.d/`, so adding a fork like `ik_llama.cpp` or a brand-new server doesn't require modifying Chassis's core code.

---

## Prerequisites

- **OS & GPU:** Linux or Windows with an NVIDIA GPU and working `nvidia-smi` (CUDA 12/13 runtime).
- **Python:** 3.12+ (`python3 --version` / `python --version`).
- **`uv`:** Recommended for fast virtualenvs and confined Python engines (`uv --version`).
- **`npm`** *(optional)*: Only needed if rebuilding the React Web SPA from `web/`.
- **`bwrap`** *(optional, Linux)*: Only needed if opting into `bwrap --unshare-net` worker sandboxing.

---

## Installation & Setup

Chassis offers **two first-class setup paths** — pick whichever fits your workflow:

### Option A — Interactive Terminal Setup Wizard

Clone the repo and run the bootstrap script. It creates `.venv`, confines all caches inside `CHASSIS_HOME` (default `~/.local/share/chassis`), persists a `.chassis-home` pointer, generates a confined `./chassis` (`.\chassis.ps1`) launcher, and launches the animated `chassis init` wizard:

```sh
# Linux
git clone <repo-url> Chassis && cd Chassis
./setup.sh
```

```powershell
# Windows PowerShell 5.1+ / 7+
git clone <repo-url> Chassis; cd Chassis
.\setup.ps1
```

To choose a custom workspace location or run a clean-room install ignoring pre-installed system binaries on `PATH`:

```sh
./setup.sh --chassis-home /path/to/chassis-home --ignore-system-binaries
```

### Option B — AI-Agent-Guided Setup (Step-by-Step)

Prefer to have an AI coding agent (Claude Code, Codex, Cursor, Gemini CLI, Pi, etc.) walk you through setup one confirmed step at a time? Point your agent at **[setup.md](setup.md)**:

> *"Follow `setup.md` step by step to set up Chassis on this machine."*

`setup.md` enforces a strict inform → summarize → confirm → execute protocol using atomic `--json` CLI primitives, covering workspace bootstrap, hardware discovery, confined `llama-swap` + engine provisioning, safe `HF_TOKEN` entry, multi-GPU config placement, calibration, and Quick Connect verification.

> **Workspace Resolution Order:** Chassis resolves `CHASSIS_HOME` in strict precedence order:
> `--chassis-home` flag → `CHASSIS_HOME` env var → repo-local `.chassis-home` pointer → existing legacy `~/.chassis` → canonical default `~/.local/share/chassis`.

---

## Daily Usage

### Launch the Web UI (+ PWA)

```sh
# Linux
./start.sh

# Windows
.\start.ps1
```

This starts the control-plane daemon at `http://127.0.0.1:8420` (and opens your browser unless `--no-open` is passed). The Web SPA provides seven core tabs plus a dynamic plugin rail and `Ctrl/Cmd+K` Command Palette:

1. **Launchpad** — API-Role-first launch bays with role-colored Swap Bench cards (pin/swap Configs by user-defined tags, Quick Test, Launch/Stop), a 5-section **Config Inspector** (unified context combobox, companion toggles/pickers, YAML export), and an All Configs section filterable by tags/starred/search.
2. **Models** — `ModelFamily` browser with family-level default tags (synced to family configs), organized **Companion Files** (`Image / Media`, `Drafters`, `Abliteration`, per-family `Chat Templates`), zero-copy external roots, and an in-app Hugging Face browser & resumable downloader.
3. **Engines** — Hardware-matched engine catalog, `doctor` diagnostics, staged candidate update diffs, and 1-click promote/rollback.
4. **Benchmarks** — Spreadsheet-style Performance Matrix (local SQLite runs + imported external CSV/TSV/JSONL sheets), sweep launcher, 1-click **Copy TSV**, and `.chassis-recipe.json` import/export.
5. **Rig** — Live N-GPU instrument cards, PCIe/P2P topology, Host RAM/swap pressure, flat API Roles (`config/roles.yaml`), optional power profiles, and live log tailer.
6. **Network** — Daemon/router bind hosts and ports for Local (localhost) and LAN (`0.0.0.0`) serving, allowed LAN hosts, Tailscale Serve HTTPS identity, and optional daemon/router authentication & API-key management.
7. **Settings** — Appearance (themes **Light**, **Dark**, **Catppuccin**, **Tokyo Night**, **Nord**, thermal thresholds), power profiles, `HF_TOKEN`, GPU headroom & external model roots, sandbox & `EgressWatchdog` audit viewer, and hardware drift alerts.

### CLI Cheat Sheet

After running `setup.sh` / `setup.ps1`, use the generated confined launcher `./chassis` (or `.\chassis.ps1`) so `CHASSIS_HOME` and all caches stay pinned automatically:

```sh
# Inspect workspace, confinement, and clean-room environment status
./chassis info --json
./chassis doctor env --json

# Discover hardware and provision router + engines
./chassis hardware probe --save --json
./chassis engine install llama-swap --json
./chassis engine catalog --match-hardware --json
./chassis engine install llama.cpp:baseline --json
./chassis engine doctor llama.cpp:baseline --json

# Manage secrets safely (hidden terminal prompt; never echoed)
./chassis secrets set HF_TOKEN --prompt
./chassis secrets status --json
./chassis secrets mint-router-key --json

# Register zero-copy model roots or download from Hugging Face
./chassis library roots add /path/to/models --json
./chassis library scan --json
./chassis library starters --fit --json

# Manage tags (family-wide or per-config) and per-family chat templates
./chassis tag list --json
./chassis tag add coding --family <family_id> --json
./chassis template import <path_or_hf_repo> --family-id <family_id>

# Create configs (with GPU pinning, companions & tags), pin API Roles, and calibrate
./chassis config create my-model --artifact <artifact_id> --engine llama.cpp:baseline --gpu gpu0 --n-ctx 8192 --chat-template <template_id> --abliteration /path/to/decensor.gguf --validate --json
./chassis config placement my-model --gpu gpu1 --validate --json
./chassis role set chatting my-model --json
./chassis bench quick --config my-model --calibrate --json

# Start/manage decoupled router and control-plane daemon
./chassis router start --json
./chassis daemon start --json
./chassis router status --json
./chassis daemon status --json

# Stage, canary-test, promote, or roll back upstream updates
./chassis update assess llama-swap --version <ver> --source <url> --binary-relpath llama-swap --sha256 <sha>
./chassis update promote llama-swap --version <ver>
./chassis update rollback llama-swap
```

### Connecting Clients (Quick Connect)

Chassis separates its two HTTP surfaces:
- **Control-plane daemon (`http://127.0.0.1:8420`):** Tokenless by default on localhost and opt-in LAN (protected by strict `Host`/`Origin` middleware); optionally require `CHASSIS_ADMIN_TOKEN` (Bearer header or `HttpOnly` HMAC browser session via `POST /api/v1/auth/session`) for localhost (`--require-local-auth`) or remote LAN (`--require-remote-auth`).
- **Inference router (`http://127.0.0.1:8080`):** Authenticated by default via `config/auth.yaml` (`sha256:` hashed Bearer keys; toggleable in the Network tab). Use `CHASSIS_ROUTER_ADMIN_TOKEN` (in `config/secrets.env`) or mint a dedicated client key with `./chassis secrets mint-router-key --json`.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <ROUTER_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chatting",
    "messages": [{"role": "user", "content": "Reply with: chassis ready"}],
    "max_tokens": 400
  }'
```

*(For reasoning/thinking models, use `max_tokens >= 256` so the reasoning trace does not exhaust the output budget before emitting `content`.)*

---

## Security & Isolation

- **Zero-Leakage Secrets:** Control-plane tokens and `HF_TOKEN` live in `chmod 0600` `config/secrets.env`; router API keys are stored only as `sha256:` hashes in `chmod 0600` `config/auth.yaml`. Worker subprocesses use a strict environment allowlist and never inherit `secrets.env`.
- **Network Isolation Split:** Opt-in Linux `bwrap --unshare-net` workers have zero outbound network access at the kernel namespace level; `EgressWatchdog` (local logging HTTP/HTTPS proxy with domain allowlist) governs mediated downloads and networked plugins.
- **Opt-In Clamped Power Control:** Read-only NVML telemetry requires zero elevation everywhere. Optional Linux wattage sweeps use a root-owned, SHA-256-pinned `chassis-priv-helper` clamped to NVML bounds and a rig PSU cap, with automatic crash recovery via `config/recovery_journal.json`.

---

## Plugin Ecosystem

Chassis exposes versioned `/api/v1/*` APIs, scoped `plugin.json` tab manifests, `router_exclusive` / `ephemeral_worker` evaluation leases, and SHA-256 provenance snapshots (`GET /api/v1/provenance/{target_id}`) designed for companion tools:

- **Chariot** — Exhaustive quality evaluation with exclusive GPU leases and immutable provenance snapshots.
- **Canary** — Power-user chat frontend with live config/role switching, thinking controls, and telemetry.
- **ComfyUI** — Shared GPU capacity-pool scheduling alongside LLMs via `llama-swap`.

---

## Documentation

| Document | Purpose |
| --- | --- |
| **[AGENTS.md](AGENTS.md)** | Agent orientation guide: workspace layout, CLI quick reference, and common workflows |
| **[setup.md](setup.md)** | Canonical step-by-step agent-driven setup playbook (Phases 0–7) |
| **[docs/ADD_ENGINE_GUIDE.md](docs/ADD_ENGINE_GUIDE.md)** | Authoring, forking (`extends:`), validating, and tuning declarative YAML engines |
| **[docs/ADD_MODEL_GUIDE.md](docs/ADD_MODEL_GUIDE.md)** | Onboarding models, `ModelFamily` companions, and new GGUF architectures |
| **[docs/UPDATE_GUIDE.md](docs/UPDATE_GUIDE.md)** | Staging, assessing, canarying, promoting, and rolling back upstream releases |

---

## Development & Testing

```sh
# Install dev extras
uv pip install --python .venv/bin/python -e ".[hf,dev]"

# Lint & run unit / contract / integration tests (CPU-only with FakeNVML)
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/unit/ tests/contract/ tests/integration/

# Typecheck & build Web SPA
npm --prefix web run typecheck
npm --prefix web run build
```

---

## License

Chassis is released under the [MIT License](LICENSE).
