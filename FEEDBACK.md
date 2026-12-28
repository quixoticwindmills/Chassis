# Chassis Setup Session — Feedback & Friction Report

**Date:** 2026-12-27
**Session goal:** Clean, self-contained Chassis install in `/home/grey/Utilities/Chassis`, ignoring all pre-installed local LLM software (`~/.local/bin/llama-server`, `~/.local/bin/llama-swap`, `~/Models`, `~/.cache/huggingface`, `~/Utilities/llamAmpere`, etc.), following `setup.md` phase by phase.
**Outcome:** Setup succeeded and is running (`daemon` healthy on `127.0.0.1:8420`, `router` on `127.0.0.1:8080`, calibrated `muse-glimmer-30b` slot bound exclusively to `gpu1`, verified chat completion), **but only after multiple workarounds, clarification rounds, and two code fixes** that a fresh user or AI agent should not have to perform.

This document records every issue, ambiguity, and near-miss encountered, with file references and concrete recommendations.

---

## 1. Executive Summary — Top Pain Points

| # | Severity | Area | Issue |
| --- | --- | --- | --- |
| 1 | **High** | Docs / Defaults | Three contradictory `CHASSIS_HOME` defaults across `setup.md`, `setup.sh`, `core/workspace.py`, and `docs/SPEC.md` |
| 2 | **High** | CLI / Tests | `chassis bench quick --calibrate` completely broken against `BenchmarkRunner` on any real install; playbook integration test only covers the analytical fallback |
| 3 | **High** | Confinement | Silent PATH fallback to pre-installed `llama-swap` when not in `upstream.lock.json`; `llama-swap` provisioning undocumented in playbook |
| 4 | **High** | Confinement / Git | `config/` + `data/` not gitignored when `CHASSIS_HOME` is the repo root — `config/secrets.env` was exposed to accidental commit; `.gitignore` had to be edited manually |
| 5 | **High** | Env persistence | No durable, documented way to bind commands to a chosen `CHASSIS_HOME`; `start.sh` ignored it; every CLI call needed `--chassis-home` |
| 6 | **Medium** | Docs / Secrets | No CLI or documented procedure to set `HF_TOKEN`; user resorted to `hf_token.md` in the repo root (secret leak risk) |
| 7 | **Medium** | Docs / Multi-GPU | `slot create` hardcodes `hw.gpus[0]`; no CLI option for GPU placement, yet playbook forbids hand-editing slot YAML |
| 8 | **Medium** | Docs / Auth | "localhost tokenless" contradicts router returning `401 unauthorized`; daemon auth vs `llama-swap` `auth.yaml` keys not explained |
| 9 | **Medium** | Caches | `UV_PYTHON_INSTALL_DIR`/`UV_CACHE_DIR` documented, but `HF_HOME` and `npm_config_cache` are not — default caches leak to `~/.cache` and `~/.npm` |
| 10 | **Medium** | CLI / JSON | `--json` output polluted with hundreds of lines of engine stderr, breaking machine-parseability |
| 11 | **High** | Agent workflow | Setup must be **much more step by step**: the agent should inform the user and ask for confirmation at every step; `setup.md` §2 is too loose and allows batching phases and silent workarounds |

---

## 2. `CHASSIS_HOME` Defaults & Environment Wiring

### 2.1 Contradictory defaults caused immediate confusion

The user initially said "everything set to this folder", then answered "let's go with chassis defaults" when asked where to put the workspace. That answer was ambiguous because **the codebase and docs disagree on what the default is**:

| Source | Default |
| --- | --- |
| `setup.md:56` | `$HOME/.local/share/chassis` on Linux |
| `setup.sh:4` | `$HOME/.local/share/chassis` |
| `src/chassis/core/workspace.py:26` | `$HOME/.chassis` |
| `docs/SPEC.md:78` | `~/.chassis` or `./chassis-workspace` |

`setup.md` Phase 0 says "Confirm `CHASSIS_HOME` with the user (default: `$HOME/.local/share/chassis`)", while `Workspace()` — the actual runtime default if the env var is unset — resolves to `~/.chassis`. This forced an extra clarification round before any files could be created.

**Recommendation:**
- Pick one canonical default and use it in `setup.md`, `setup.sh`, `setup.ps1`, `Workspace`, `docs/SPEC.md`, and `--help` text. Make `Workspace` the single source of truth (e.g. `setup.sh` reads the default from a shared constant).
- Have `chassis` print the effective `CHASSIS_HOME` in `chassis version` or a new `chassis info` command so agents/users can verify the target in one read-only call.

### 2.2 No durable binding after `setup.sh`

`setup.sh` exports `CHASSIS_HOME`, `UV_PYTHON_INSTALL_DIR`, and `UV_CACHE_DIR` **only inside its own process**. Once it exits, subsequent shells have no `CHASSIS_HOME`, so:
- Every command must repeat `--chassis-home /home/grey/Utilities/Chassis` (as `setup.md` does).
- Forgetting it silently writes to `~/.chassis` — a different workspace, with different DB, secrets, and engines.
- `start.sh` (before this session) did **not** set `CHASSIS_HOME` at all, so `./start.sh` could launch the GUI against the wrong workspace even after `./setup.sh --chassis-home <repo>`.
- `setup.sh` uses `--home` (alias) for `init --workspace-only`, while every playbook command uses `--chassis-home`; minor inconsistency that makes copy/paste error-prone.

**Workaround applied this session:** created `./chassis` launcher exporting `CHASSIS_HOME="$ROOT_DIR"`, `UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR`, `HF_HOME`, and `npm_config_cache`, and patched `start.sh` to default `CHASSIS_HOME` to its own directory.

**Recommendation:**
- Ship an official confined launcher (e.g. `./chassis` or `./activate` / `.envrc`) generated by `setup.sh`, with `CHASSIS_HOME` pinned to the chosen directory and all cache env vars set.
- Alternatively (or additionally), write a small `config/home` / `.chassis-home` pointer so the CLI resolves the workspace consistently without requiring the env var on every invocation — with an explicit override hierarchy documented (`--chassis-home` > `CHASSIS_HOME` > local pointer > canonical default).
- Make `start.sh`, `setup.sh`, `setup.ps1`, and `start.ps1` share that resolution logic.

---

## 3. Confinement Gaps ("Clean Setup" Is Not Enforced)

The user's central requirement was *everything in this folder, ignore all pre-installed local LLM stuff*. The playbook gets most of the way there, but several leaks/hazards remain.

### 3.1 Silent fallback to system `llama-swap` (critical for clean-room setups)

`src/chassis/cli/main.py:1352-1355` and `1564-1566`:

```python
try:
    binary = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
except Exception:
    w = _sh.which("llama-swap")
    binary = Path(w) if w else None
```

At Phase 4 (`slot create --validate`) and Phase 6 (`router start`), no `llama-swap` entry exists in `upstream.lock.json` yet, so **both silently resolve `/home/grey/.local/bin/llama-swap`** — the exact pre-installed binary the user asked to ignore. This was caught only by reading the source before starting the router; nothing in the CLI output warned about it.

`setup.md` Phase 2 covers only inference engines (`llama.cpp:baseline`, etc.) and never mentions provisioning `llama-swap`. The playbook's integration test (`tests/integration/test_setup_md_flow.py:53-59`) actively relies on a fake `llama-swap` on `PATH`, normalizing this behavior rather than flagging it.

**Workaround applied:** ran `chassis engine install llama-swap` (staged v286 into `data/bin/pkg/llama-swap/v286/llama-swap`) before recompiling the router config.

**Recommendation:**
- Add `chassis engine install llama-swap` as an explicit, mandatory step in `setup.md` Phase 2, before `slot create --validate` and `router start`.
- In non-wizard/CLI mode, remove or gate the `shutil.which` fallback behind an explicit opt-in (`--allow-system-llama-swap`), and emit a loud warning naming the external path whenever a PATH binary is used.
- Add a `chassis doctor env` / `chassis info` command that lists every external LLM binary/cache visible on `PATH` or in default cache locations, so "clean room" can be verified.

### 3.2 `config/` and `data/` are not gitignored

With `CHASSIS_HOME` set to the repo root, `setup.sh` creates `config/secrets.env` (chmod 0600, contains `CHASSIS_ROUTER_ADMIN_TOKEN`, `CHASSIS_DAEMON_TOKEN`, and later `HF_TOKEN`) and `data/` (~13 GB of models and binaries) directly inside the git working tree. `.gitignore` only ignored `chassis-workspace/`, `.chassis/`, `.venv/`, and `*.sqlite` — so `git status` showed `?? config/` and `?? data/`.

A `git add .` at that point would have staged the secrets file. `setup.md` never warns about locating `CHASSIS_HOME` inside a git repo or protecting `secrets.env`.

**Workaround applied:** added `/config/` and `/data/` to `.gitignore`.

**Recommendation:**
- Either detect a git repo at `CHASSIS_HOME` and refuse/warn with an offer to auto-update `.gitignore` (including `config/secrets.env`, `config/auth.yaml`, `data/`), or add those patterns preemptively to the repo's `.gitignore`.
- Document the risk in `setup.md` Phase 0 when the chosen home is inside a repository.

### 3.3 Incomplete cache confinement

`setup.md:33-36` and `setup.sh:30-31` confine only `UV_PYTHON_INSTALL_DIR` and `UV_CACHE_DIR`. During this session we additionally had to export:

- `HF_HOME="$CHASSIS_HOME/data/cache/hf"` (otherwise `huggingface_hub`/`hf` writes to `~/.cache/huggingface`)
- `npm_config_cache="$CHASSIS_HOME/data/cache/npm"` (otherwise `npm --prefix web install` writes to `~/.npm`)

Also note `setup.sh` builds the Web SPA with `npm --prefix "$ROOT_DIR/web" install` even if `src/chassis/web/dist/index.html` exists — fine in this session (bundle was prebuilt), but a fresh clean install would touch `~/.npm` unless `npm_config_cache` is set.

**Recommendation:** make `Workspace.uv_env()` (or a single `Workspace.confined_env()`) also set `HF_HOME`, `HF_HUB_CACHE`, `XDG_CACHE_HOME`, and `NPM_CONFIG_CACHE` under `$CHASSIS_HOME/data/cache/`, and have `setup.sh`/`setup.ps1` export the full set. Document the complete list in `setup.md`.

### 3.4 Wizard can still discover external binaries

`src/chassis/cli/wizard/state.py:46` (`detect_local_binaries`) uses `shutil.which`, so `chassis init` (the interactive wizard) would likely detect and offer the pre-installed `llama-server`/`llama-swap` as `local_binary` overrides. `setup.md` recommends `--no-wizard` for agent-driven setup, but does not state that the wizard is unsafe for clean-room installs or how to run it isolated from `PATH`.

**Recommendation:** document a "clean-room setup" recipe in `setup.md` (`--no-wizard` + confined env + no external roots + no `local_binary` entries), and add a wizard flag like `--ignore-system-binaries`.

---

## 4. Benchmark / CLI Bugs & Test Coverage Gap

### 4.1 `chassis bench quick --calibrate` failed three different ways

`setup.md` Phase 6 mandates `chassis bench quick --slot <slot_id> --calibrate --chassis-home <path> --json` as the calibration smoke test. On this real install it crashed three times in a row:

1. `TypeError: BenchmarkRunner.__init__() got an unexpected keyword argument 'bench_repo'`
2. After fixing that: `AttributeError: 'BenchmarkRunner' object has no attribute 'create_run'`
3. After fixing that: missing `adapter`, `engine_version`, `template_path`, `lora_paths` expected by `create_sweep_run`/`execute_run`

`src/chassis/cli/main.py` `bench_quick` had drifted from `BenchmarkRunner` (`src/chassis/bench/runner.py:615, 664, 779`). The working call pattern already existed 900 lines earlier in the same file (`bench sweep`, line 617) — so this was pure drift, not a design change.

**Fix applied this session:** rewrote `bench_quick` to use `db=db`, `config_store=store`, `create_sweep_run(..., engine_version=..., mode="calibrate" if calibrate else "quick", profile_name="quick", adapter=adapter, hw=hw)`, and `execute_run(..., adapter=adapter, template_path=..., lora_paths=..., pause_router=...)`.

### 4.2 Why CI did not catch it

`tests/integration/test_setup_md_flow.py:112-114` runs `bench quick --calibrate --json` and asserts `calibrated is True`, **but no engine binary is provisioned in that test**, so `bench_quick` takes the analytical fallback branch (`main.py:1544-1558`, returns `status: analytical_only`, `calibrated: true`) and never constructs `BenchmarkRunner`. The test verifies the documented command string, not the real execution branch that every actual user hits.

**Recommendation:**
- Add an integration test with a fake-but-executable engine binary and lockfile entry so `bench_quick` exercises the `BenchmarkRunner` branch, or run a `real_binaries`-marked test (marker already defined in `pyproject.toml`).
- Add a static/API-contract test asserting CLI call sites match `BenchmarkRunner.__init__`, `create_sweep_run`, and `execute_run` signatures (or use explicit keyword-only dataclasses/typed helpers shared by CLI and daemon).

### 4.3 `--json` output is not clean JSON

The calibration run emitted **366 lines** of llamAmpere feature-flag logs and llama-server stderr to stdout/stderr before the final JSON object. An agent parsing `--json` output with `json.loads(res.stdout)` would fail; we had to rely on the trailing JSON block.

**Recommendation:** in `--json` mode, redirect engine/worker stderr to `data/logs/` (and include the log path in the JSON payload), keeping stdout strictly JSON.

### 4.4 Calibration trials include known-failing KV-quant variants

During calibration, several trials failed with:

```
E llama_init_from_model: quantized V cache requires flash_attn to be enabled
```

even though the overall run reported `status: completed` and `calibrated: true`. Given `setup.md`'s "never skip gates" rule and `engine doctor` emphasis, an agent seeing these failures has no way to tell whether they are expected variant probing or a real misconfiguration.

**Recommendation:** preflight `-fa` compatibility for quantized KV trials (or label such failures as `expected_unsupported_variant` in the summary), and include a short `warnings` list in `bench quick --json` output.

---

## 5. Documentation Vagueness & Missing Playbook Steps

### 5.1 No documented way to set `HF_TOKEN`

`setup.md:133` says: *"set `HF_TOKEN` in `config/secrets.env` first if the repo is gated — never echo the token"*. There is:
- no CLI command to set it (`chassis secrets set HF_TOKEN`, `chassis auth ...`),
- no documented file format for `secrets.env` (`KEY=VALUE`, quoting rules, reload behavior),
- no documented safe-import workflow for an existing token or token file.

When the user asked to set an HF token and chose "import from existing HF cache", there was no token in `~/.cache/huggingface/token` or `hf auth whoami`; the user then pasted it into `hf_token.md` **in the repo root**, creating a secret-leak risk until removed. The only programmatic path was calling `SecretsStore(ws).set_secret("HF_TOKEN", ...)` directly via Python.

**Recommendation:**
- Add `chassis secrets set HF_TOKEN --stdin` / `--from-file <path>` (chmod 0600, never echoes, deletes nothing implicitly), plus `chassis secrets status` showing only key names and masked lengths.
- Document `HF_TOKEN` setup in `setup.md` Phase 0/3, including the safe file-import flow and a warning not to place tokens in the repo tree.

### 5.2 No CLI for GPU placement; playbook forbids the only workaround

`setup.md:154`: *"Never hand-edit `slots.d/*.yaml` or `roles.yaml` when a CLI command exists."*

But `chassis slot create --help` has **no GPU selection flags**, and `src/chassis/cli/main.py:1374-1378` hardcodes:

```python
gpu_bindings = ([_SGB(pool=hw.gpus[0].pool, ...)] if hw.gpus else [])
```

The user explicitly requested "single gpu1 usage" (the headless 3090, `0000:0a:00.0`, 24.3 GiB usable vs gpu0 display-attached 23.5 GiB). There was no documented CLI path to achieve this. **Workaround applied:** created the slot with the CLI, then mutated `slot.placement.gpus` through `ConfigStore` in Python and recompiled/validated via `_compile_and_promote_router`.

**Recommendation:** add `--gpu <pool|pci_bus_id|gpu_uuid>` (repeatable) to `slot create`, plus a `slot placement` subcommand; document multi-GPU placement in `setup.md` Phase 4.

### 5.3 "Localhost tokenless" vs router `401 unauthorized`

`setup.md` Phase 5 calls Option B "localhost is tokenless", and Phase 6 says setup is complete only when *"a Quick Connect chat completion succeeds"*. However, the first read-only check `curl http://127.0.0.1:8080/v1/models` returned:

```json
{"error": {"message": "unauthorized: invalid or missing API key", "type": "authentication_error"}}
```

`config/auth.yaml` contained 1 hashed key (written by router/daemon startup), while `CHASSIS_ROUTER_API_KEY` in `secrets.env` was `None`. `CHASSIS_DAEMON_TOKEN` / `CHASSIS_ROUTER_ADMIN_TOKEN` worked as `Authorization: Bearer ...`, but nothing in `setup.md` explains:
- that "localhost tokenless" applies to **daemon** `Host`/`Origin` middleware only, not `llama-swap`'s `auth.yaml` inference API,
- which token to use for a Quick Connect chat completion,
- how `config/auth.yaml` keys are minted and rotated, and why `CHASSIS_ROUTER_API_KEY` is unset.

**Recommendation:** add a short "Authentication model" section to `setup.md` Phase 5/6 distinguishing daemon auth, router admin token, and inference API key; include one exact Quick Connect `curl` example (with a token placeholder, never literal secrets).

### 5.4 Engine catalog does not surface runtime blockers or install size

Phase 1 probe reported **`cublas_13_available: false`** (with explicit warning that Basalt/Basalt-Ampere require CUDA 13 cuBLAS), `memlock_limit_mib: 8`, and `kernel_p2p_unlocked: false`. Yet `chassis engine catalog --match-hardware --json` returned `matches_hardware: true` for every engine — including `strata:basalt-ampere` (CUDA-13 dependent), `vllm:baseline` (multi-GB PyTorch venv, marked `default_on_match: true`), and others — with no readiness flags or size estimates. An agent following the playbook blindly could provision a multi-GB engine that then fails `engine doctor`.

**Recommendation:** include `runtime_blockers`, `warnings`, and approximate `install_size_mb`/`strategy` in `engine catalog --json`, and have `--match-hardware` filter or flag engines whose `doctor` preconditions are unmet.

### 5.5 Agent setup workflow must be much more step by step (inform + ask at every step)

**Explicit user requirement:** *"The agent setup workflow should be much more step by step, and the agent should inform/ask the user every step of the way."*

`setup.md` §2 ("Agent Operating Rules") says "read-only `--json` first" and "confirm before mutating", but it reads as high-level guidance rather than a strict per-step protocol. Several phases list multiple commands in one block (e.g. Phase 1: `init` + `hardware probe`; Phase 4: `slot create` + `role set`; Phase 6: `bench quick` + `router start` + `daemon start`), inviting agents to batch commands, skip narration, or apply silent workarounds. In a setup that involves multi-GB downloads, GPU-bound calibration, secret handling, and code fixes, the user needs continuous visibility and a chance to approve or redirect at every point.

**Required protocol for agent-driven setup (`setup.md` §2):**
1. **Announce the phase and the single next action** — state exactly what the command does, which paths/binaries/caches it touches, and whether it is read-only or mutating.
2. **Summarize every read-only result before any decision** — e.g. hardware table, engine catalog with hardware-fit notes, starter tiers, port availability, resolved `CHASSIS_HOME` and cache environment.
3. **Ask before every choice or mutation** — home path, engine selection, exact repo/file/quant and download size, slot ID / `n_ctx` / `parallel` / GPU binding, role, security mode, HF token handling, and env/launcher wiring. Present concrete options with a recommended default and trade-offs.
4. **Execute one atomic step at a time** — do not chain multiple phases or mutations into one shell call; wait for each result and report it before moving on.
5. **Report the outcome and the next step, then ask again** — explicitly include gate results (`engine doctor`, `llama-swap -validate`, `bench quick --calibrate`, health/completion checks), and stop on any non-zero gate until resolved with the user.
6. **Never apply silent workarounds** — any deviation from the documented playbook (using a system binary, editing `.gitignore`, patching CLI code, mutating slot placement via `ConfigStore`, importing a token from a file) must be explained and confirmed first.
7. **Never echo secrets** — refer to tokens by name only and mask values; no raw token in chat, logs, or shell history.

**Why this matters in this session:** several steps that could easily have been invisible required explicit user visibility and approval — the silent PATH fallback to pre-installed `llama-swap`, the `bench quick` CLI crash and source fix, adding `/config/` and `/data/` to `.gitignore`, importing `HF_TOKEN` from `hf_token.md`, forcing `gpu1` placement via `ConfigStore`, and creating the local `./chassis` launcher. A more granular inform/ask rhythm makes the resulting setup auditable and reproducible rather than a black box. Ambiguity-driven duplicate questions (home path ×2 because of conflicting defaults, token input method ×2 because the cache had no token) should be eliminated by fixing the underlying docs/CLI, **not** by reducing step-by-step communication.

### 5.6 Minor doc/CLI inconsistencies

- `setup.sh` calls `chassis init --workspace-only --home "$CHASSIS_HOME"` while the playbook uses `--chassis-home`; document `--home` as an alias or standardize on `--chassis-home`.
- `setup.md` Phase 0 lists prerequisites (`python3`, `uv`, `npm`, `nvidia-smi`) but no command to check them in one shot; `chassis hardware probe` already reports `uv_available`, `git_available`, `cmake_available`, etc. — mention that.
- `setup.md` Phase 7 troubleshooting covers CUDA 13, AppArmor/bwrap, WDDM, `llama-swap -validate`, recovery journal, and stale services, but not: PATH-binary fallback, `--json` log pollution, `bench quick` broken CLI, or `HF_TOKEN` setup.

---

## 6. UX / Model-Serving Gotchas (Lower Severity)

- **Reasoning models + small `max_tokens`:** the first Quick Connect completion used `max_tokens: 32` and returned `content: ""` with `completion_tokens: 32` — Muse-Glimmer's reasoning trace consumed the entire budget (`reasoning_effort` defaults to `xhigh` in its chat template). Raising to 400 returned `content: "chassis ready"` plus reasoning. Worth a note in `setup.md` Phase 6 that smoke tests on reasoning models should use a larger token budget (≥256) or check `usage` rather than `content` alone.
- **Hardware warnings lack remediation links:** the probe's `runtime_readiness.warnings` (8 MiB `RLIMIT_MEMLOCK`, missing `libcublas.so.13`, locked P2P BAR1) are useful but only partially cross-referenced in `setup.md` Phase 7. Include concrete remediation pointers directly in the probe output.

---

## 7. Prioritized Action List

**P0 — Fix before recommending to another user**
1. Fix `bench quick` CLI/Runner drift (done in this session) and add a test that exercises the real `BenchmarkRunner` branch.
2. Eliminate silent PATH fallback for `llama-swap`; document `chassis engine install llama-swap` in `setup.md` Phase 2.
3. Protect `config/` and `data/` in `.gitignore` (done in this session) and warn when `CHASSIS_HOME` is inside a git repo.
4. Resolve the three conflicting `CHASSIS_HOME` defaults into one canonical value.
5. Rewrite `setup.md` §2 as a strict, step-by-step inform/ask protocol (announce each action, summarize read-only output, confirm every choice/mutation, execute one atomic step at a time, report result + next step, never apply silent workarounds).

**P1 — Make "clean setup" actually turnkey**
5. Ship a confined launcher / persisted home pointer so future commands never fall back to `~/.chassis` (prototype added in this session as `./chassis` + `start.sh` patch).
6. Confine all caches in `Workspace.confined_env()` (`UV_*`, `HF_HOME`, `npm_config_cache`, `XDG_CACHE_HOME`) and in `setup.sh`/`setup.ps1`.
7. Add `chassis secrets set HF_TOKEN` and document safe token import in `setup.md`.
8. Add `slot create --gpu <pool|uuid|pci>` (or equivalent) and revise the "never hand-edit" rule accordingly.
9. Document daemon auth vs router `auth.yaml` inference auth, with a working Quick Connect example.

**P2 — Polish & diagnostics**
10. Keep `--json` stdout strictly JSON; log worker stderr to `data/logs/` and include the log path in payloads.
11. Surface `runtime_blockers`, warnings, and size estimates in `engine catalog --json`.
12. Add `chassis info` / `chassis doctor env` showing effective home, confined paths, provisioned binaries, and external LLM binaries on `PATH`.
13. Expand Phase 7 troubleshooting with the new failure modes (PATH fallback, `--json` log pollution, `bench quick` drift, `HF_TOKEN` import, multi-GPU placement, gitignore protection).

---

## 8. Appendix — Session Evidence

**Environment:** Linux (`7.0.0-48-generic`), 2× RTX 3090 (`sm_86`, 24 GiB each), driver 595.71.05, CUDA 13.2 runtime with `libcublas.so.12` only, Python 3.13.13, uv 0.13.5, npm 9.2.0, Ryzen 5 5600X, 62 GiB RAM.

**Errors hit verbatim:**
- `TypeError: BenchmarkRunner.__init__() got an unexpected keyword argument 'bench_repo'`
- `AttributeError: 'BenchmarkRunner' object has no attribute 'create_run'`
- `E llama_init_from_model: quantized V cache requires flash_attn to be enabled` (alternate calibration trials)
- `{"error": {"message": "unauthorized: invalid or missing API key", "type": "authentication_error"}}` on `GET /v1/models`
- `Not logged in. Run hf auth login first.` from `hf auth whoami` (no token in HF cache)

**Files changed to complete setup cleanly:**
- `src/chassis/cli/main.py` — repaired `bench_quick` against current `BenchmarkRunner` API.
- `.gitignore` — added `/config/` and `/data/`.
- `start.sh` — default `CHASSIS_HOME` to its own directory + confined cache env exports.
- `chassis` (new) — confined launcher script exporting `CHASSIS_HOME`, `UV_*`, `HF_HOME`, `npm_config_cache`.

**Verification:** `daemon status` → `running: true, healthy: true`; `router status` → running with `data/bin/pkg/llama-swap/v286/llama-swap`; `v1/models` → `chatting`, `muse-glimmer-30b`; `v1/chat/completions` (`max_tokens: 400`) → `content: "chassis ready"`; `nvidia-smi` → only `gpu1` at ~11.1 GiB, `gpu0` idle.
