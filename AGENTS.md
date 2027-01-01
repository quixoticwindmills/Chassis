# Chassis — Agent Orientation Guide

Hardware-adaptive local LLM serving and optimization control plane. Always use `./chassis` (CLI) and `.venv/bin/pytest` (tests) rather than system Python.

## Workspace & Runtime Layout

- **Repo**: `src/chassis/` (`engines/`, `bench/`, `cli/`, `core/`, `daemon/`, `db/`, `ecosystem/`, `hardware/`, `library/`, `router/`, `updates/`, `worker/`), `docs/`, `tests/`, `web/`.
- **Runtime home** (`$CHASSIS_HOME`, resolved from `.chassis-home`):
  - `config/configs.d/<config_id>.yaml` — runnable model configs (`RunConfig`, `schema_version: 2`)
  - `config/roles.yaml` — flat v2 API Roles (`RolesConfig(roles=[ApiRole(...)])`, pure `role -> config_id` pins)
  - `config/engines.d/**/*.yaml` — user/local engine manifests (override or extend built-ins)
  - `config/settings.json`, `config/hardware.json`, `config/upstream.lock.json`
  - `data/models/` — local model & drafter files (never `grep -r` over `data/`!)
  - `data/bin/pkg/<engine>/<ver>/` — versioned staged engine binaries & colocated `.so` libs
  - `data/cache/artifacts_index.json` — scanned artifact index (`artifact_id`, `format`, `quant`, `path`)
  - `data/db/chassis.sqlite` — telemetry & benchmark history (`benchmark_runs`, `benchmark_trials`, `benchmark_gpu_metrics`)
  - `data/logs/` — daemon, worker, and benchmark logs

## CLI Quick Reference

```bash
./chassis info                                      # Paths, versions, environment
./chassis doctor env                                # Host & installation checks

# Engines
./chassis engine list                               # All resolved engines + HW match
./chassis engine show <id> --resolved --sources     # Merged manifest & load order
./chassis engine validate <path.yaml>               # Schema, extends, and AST checks
./chassis engine install <id>                       # Provision binary/build/venv
./chassis engine doctor <id>                        # Binary, HW, and CLI help probe
./chassis engine canary <id> --artifact <art_id>    # Ephemeral worker + 1s sanity gate
./chassis engine schema --out docs/engine_manifest.schema.json

# Library & Models
./chassis library download <hf_repo> --file <glob>  # Chassis's confined EgressWatchdog-governed httpx downloader (huggingface_hub with hf_xet optionally available in .venv via .[hf] for manual downloads; never raw curl for multi-GB HF files)
./chassis library scan                              # Re-index model roots
./chassis library list [--json]                     # List artifact_id, format, quant, size, path

# Configs, Tags & API Roles (3-tier: Models -> Configs with user-defined tags -> API Roles)
./chassis config list [--tag <tag>]                 # List configs (CONFIG_ID, ENGINE, QUANT, GPUS, CTX, TAGS, ROLES, STATUS)
./chassis config show <config_id> [--launch-spec]   # Inspect YAML or rendered argv + env
./chassis config create / configure / placement     # Create or update configs (--tag, --chat-template, --mmproj, --drafter, --abliteration, --expose-in-api, --power-profile)
./chassis config enable / disable / delete <id>     # Delete/disable unpins referencing API Roles
./chassis tag list [--json]                         # List all existing tags across Roles, Families, and Configs
./chassis tag add / remove / set <tag> --family <id> | --config <id>  # Manage family-wide (synced) or per-config tags
./chassis template import <src> --family-id <id>    # Import & validate a .jinja chat template scoped to a model family
./chassis role list                                 # ROLE_ID, LABEL, CONFIG_ID, ENGINE, STATUS
./chassis role create <id> [--config <id>]          # Create an API Role, optionally pinned
./chassis role set <role_id> <config_id>            # Pin (validates config exists & enabled)
./chassis role unset / delete <role_id>             # Unpin (keep role) / delete role

# Benchmarks
./chassis bench run --config <config_id> --profile quick|reasonable|exhaustive
./chassis bench show <run_id> [--json]              # Per-trial decode/prefill/VRAM/sanity
./chassis bench compare <run_a> <run_b> [--json]    # Side-by-side comparison + deltas
./chassis bench share --format markdown|tsv|csv     # Privacy-scrubbed export
```

## Common Workflows

- **Add a built-in engine** (see [docs/ADD_ENGINE_GUIDE.md](docs/ADD_ENGINE_GUIDE.md)):
  1. Add YAML under `src/chassis/engines/builtins/<family>/<variant>.yaml` (prefer `extends: "llama.cpp:baseline"` for forks/patches; use `method: "git_script"` for patch+build repos).
  2. If `src/chassis/engines/manifest.py` changed, regenerate the schema: `./chassis engine schema --out docs/engine_manifest.schema.json`.
  3. Add the engine ID to `ALL_COMPONENT_IDS` in `tests/contract/test_all_adapters.py`.
  4. Verify with `chassis engine validate`, `install`, `doctor`, and `.venv/bin/pytest tests/unit/test_declarative_engines.py tests/contract/test_all_adapters.py`.
- **Add a model quant or companion** (see [docs/ADD_MODEL_GUIDE.md](docs/ADD_MODEL_GUIDE.md)):
  - Download weights via `./chassis library download` (Chassis's confined `EgressWatchdog`-governed `httpx` downloader; `huggingface_hub` with `hf_xet` is optionally available in `.venv` via `.[hf]` for manual downloads — never raw `curl` for multi-GB HuggingFace files).
  - **Companion file placement**:
    - `mmproj` / `vision` / `audio` / `media`, `drafter` (`*dflash*`, `*draft*`, `*mtp*`), and `abliteration` (`*decensor*`, `*abliterat*`, `*control-vector*`, `*cvec*`) GGUFs go in the **same folder as the model weights** (or a sibling quant subdir under `$CHASSIS_HOME/data/models/<family>/<format>/`), then run `./chassis library scan` so they are indexed as companions (not base models). Never copy/move files inside user external roots — attach them via `POST /api/v1/families/<family_id>/companions`.
    - Chat templates (`.jinja`) go into `$CHASSIS_HOME/data/templates/` via `./chassis template import <path_or_hf_repo> --family-id <family_id>` (never drop raw `.jinja` files into `data/models/`).
    - LoRAs go into `$CHASSIS_HOME/data/loras/` via `./chassis lora import <path>`.
  - **Configure companions with first-class fields** (`--mmproj`, `--drafter` + `--engine-override spec_type=...`, `--abliteration <path|auto>` + `--abliteration-mode` + `--abliteration-scale`, `--chat-template <id>`). Never pass raw `--mmproj`, `-md`, `--decensor`, `--control-vector`, or `--chat-template-file` in `--extra-arg`.
  - Run `./chassis library scan && ./chassis library list` to get the `artifact_id`, and verify rendered flags before launching with `./chassis config show <config_id> --launch-spec`.
- **Benchmark two configs**:
  - Run `./chassis bench run --config <config_id> --profile quick` on each config, then `./chassis bench compare <run_a> <run_b>`.
  - Always check both `status` and `SANITY` (`sanity_passed`) — a trial can complete speed measurements while failing the output-sanity gate.

## Invariants & Gotchas

- **Never assume or auto-tag a model or config**: Before setting tags on any new Model Family or Config, run `./chassis tag list` (or `./chassis tag list --json`), present all existing tags as concrete options (plus custom tag or none), and ask the user how they want to tag it — and whether to apply tags to the whole **Model Family** (`./chassis tag add <tag> --family <family_id>`) or only to the individual config (`./chassis tag add <tag> --config <config_id>`).
- **No `LD_LIBRARY_PATH` in `extra_env`**: `src/chassis/worker/supervisor.py` forbids `LD_LIBRARY_PATH`. Staged Linux binaries must resolve colocated libraries and any local CUDA toolkit (`~/cuda*/lib64`, `/usr/local/cuda/lib64`) via ELF `$ORIGIN` / `RUNPATH` (`provisioner.py` handles this automatically when `patchelf` is on PATH).
- **Env precedence**: Static `launch.env` provides defaults; config `engine_config_overrides` (`override_map`) take precedence over `launch.env`.
- **Schema lockstep**: `tests/contract/test_all_adapters.py` asserts `docs/engine_manifest.schema.json` matches `export_engine_manifest_json_schema()`.
- **Keep scope tight**: Do not touch unrelated files in `web/` unless the task involves the Web SPA.
