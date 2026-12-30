# Chassis — Agent-Driven Setup Playbook

## 1. Purpose & When to Use

This is the canonical playbook for AI coding agents (Claude Code, Codex, Cursor,
Gemini CLI, Pi, and similar tools) to interactively guide a user through Chassis
setup. It is a flexible, step-by-step alternative to the interactive
`chassis init` wizard: the agent runs one atomic `--json` CLI primitive at a
time, summarizes every read-only inspection, asks for user confirmation before
every choice, mutation, or multi-GB download, and only then advances to the next
step.

Use this playbook for a fresh install, a clean-room install (ignoring pre-installed
system LLM binaries and caches), a re-provision after a hardware change, or a
partial-setup resume (see Phase 7). For the one-shot interactive wizard, run
`chassis init` (or `chassis init --ignore-system-binaries` for clean-room
isolation). For an overview of the architecture and prerequisites, see
[README.md](README.md).

## 2. Agent Operating Rules (Strict Step-by-Step Protocol)

Every AI agent following this playbook **must** obey these 7 rules without
exception:

1. **Announce the phase and the single next action.** Before running any
   command, state the current phase, the exact command you are about to run,
   which paths/binaries/caches it touches, and whether it is read-only or
   mutating.
2. **Summarize every read-only result before any decision.** Run inspection
   commands with `--json` first (e.g. `chassis info --json`,
   `chassis doctor env --json`, `chassis hardware probe --save --chassis-home <path> --json`,
   `chassis engine catalog --match-hardware --chassis-home <path> --json`,
   `chassis library scan --chassis-home <path> --json`) and present a clear
   summary table before proposing choices or mutating anything.
3. **Ask before every choice or mutation.** Confirm with the user before every
   decision or state-changing step: `CHASSIS_HOME` path, gitignore handling,
   `setup.sh`/`setup.ps1`, `chassis init`, `chassis engine install` (including
   `llama-swap`), `HF_TOKEN` setup, `chassis library roots add` / `download`
   (including exact repo, file, quant, and size), companion files (`mmproj`,
   `drafter`, `abliteration`, chat templates), `chassis config create` (config ID,
   `n_ctx`, `parallel`, GPU binding), **tags** (never assume or auto-tag — list
   existing tags via `chassis tag list --json` and ask the user), `chassis role set`,
   `chassis security configure`, `chassis power verify` remediation, and service
   start. Present concrete options with a recommended default and trade-offs.
4. **Execute one atomic step at a time.** Never batch multiple phases or
   multiple mutating commands into a single shell call. Wait for each command to
   finish, inspect its result, and report it before asking to proceed to the
   next step.
5. **Report the outcome and the next step, then ask again.** Explicitly report
   every gate result (`chassis engine doctor`, `llama-swap -validate`,
   `chassis bench quick --calibrate`, `daemon status`, `router status`, and the
   Quick Connect chat completion). A non-zero exit code from any gate stops
   setup until resolved with the user.
6. **Never apply silent workarounds.** Any deviation from this playbook—using a
   system binary (`--allow-system-llama-swap`), editing `.gitignore`, patching
   source code, mutating config files directly, or importing a token from a
   file—must be explained to and explicitly confirmed by the user **first**.
7. **Never echo secrets.** Never print `config/secrets.env`, `config/auth.yaml`,
   `CHASSIS_ROUTER_ADMIN_TOKEN`, `CHASSIS_DAEMON_TOKEN`, `CHASSIS_ROUTER_API_KEY`,
   or a raw `HF_TOKEN` in chat, logs, or shell history. Refer to tokens by name
   only, and mask values as `***` when a value must be shown.

Additional invariants:
- **Confined environment:** Always respect `CHASSIS_HOME` and keep all tool
  caches confined inside it: `UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"`,
  `UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"`,
  `HF_HOME="$CHASSIS_HOME/data/cache/hf"`,
  `HF_HUB_CACHE="$CHASSIS_HOME/data/cache/hf/hub"`,
  `npm_config_cache="$CHASSIS_HOME/data/cache/npm"`, and
  `XDG_CACHE_HOME="$CHASSIS_HOME/data/cache/xdg"`.
- **Idempotency:** Every command below is idempotent: re-running a failed phase
  is safe. Prefer CLI commands over hand-editing YAML.

## 3. Phase 0 — Environment & Repo Bootstrap

Check prerequisites before touching `CHASSIS_HOME` (note: `chassis hardware probe`
also reports `uv_available`, `git_available`, and `cmake_available` once the
venv is bootstrapped):

| Check | Linux | Windows |
| --- | --- | --- |
| Python 3.12+ | `python3 --version` | `python --version` |
| `uv` | `uv --version` | `uv --version` |
| `npm` (Web SPA) | `npm --version` | `npm --version` |
| NVIDIA driver | `nvidia-smi` | `nvidia-smi` |

### Choosing `CHASSIS_HOME` (Canonical Default & Resolution Order)

Chassis resolves `CHASSIS_HOME` in strict precedence order:
1. Explicit `--chassis-home <path>` flag (alias `--home` on `chassis init`)
2. `CHASSIS_HOME` environment variable
3. Repo-local `.chassis-home` pointer file (written automatically by `setup.sh` / `setup.ps1`)
4. Legacy `$HOME/.chassis` **only if that directory already exists**
5. Canonical default: **`$HOME/.local/share/chassis`** on Linux/macOS
   (`%USERPROFILE%\.local\share\chassis` on Windows)

> **Git repository warning:** If the user chooses a `CHASSIS_HOME` inside a git
> repository (for example, the Chassis repo root itself), `config/secrets.env`
> and `data/` will be created inside the working tree. Confirm that `/config/`,
> `/data/`, `.chassis-home`, `/chassis`, and `/chassis.ps1` are listed in
> `.gitignore` before continuing.

Confirm `CHASSIS_HOME` with the user, then bootstrap the repository without
launching the interactive wizard:

```sh
# Linux / macOS
./setup.sh --no-wizard --chassis-home <path>
```

```powershell
# Windows PowerShell 5.1+ / 7+
.\setup.ps1 -NoWizard -ChassisHome <path>
```

`setup.sh` / `setup.ps1`:
- exports all confined cache variables (`UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR`,
  `HF_HOME`, `HF_HUB_CACHE`, `npm_config_cache`, `XDG_CACHE_HOME`) under
  `$CHASSIS_HOME`,
- creates `.venv`, installs Chassis editable (add `--no-hf` / `-NoHf` to skip
  Hugging Face extras), and builds the Web SPA if needed,
- writes a gitignored `.chassis-home` pointer and generates a confined launcher
  (`./chassis` on Linux/macOS, `.\chassis.ps1` on Windows) so subsequent commands
  and `./start.sh` / `.\start.ps1` automatically bind to the chosen
  `CHASSIS_HOME` without repeating `--chassis-home`,
- runs `chassis init --workspace-only --chassis-home <path> --json`.

Inspect the resolved workspace and check for any pre-installed external LLM
binaries/caches (essential for clean-room installs):

```sh
chassis info --chassis-home <path> --json
chassis doctor env --chassis-home <path> --json
```

Report the effective `CHASSIS_HOME`, resolution source, confined cache paths,
git-repo warnings (if any), and any external binaries detected on `PATH` before
proceeding.

## 4. Phase 1 — Workspace Initialization & Hardware Discovery

Initialize (or re-confirm) the workspace, then probe hardware and save the
result to `config/hardware.json`:

```sh
chassis init --workspace-only --chassis-home <path> --json
```

Then run the hardware probe (one step at a time):

```sh
chassis hardware probe --save --chassis-home <path> --json
```

Present a summary table to the user from the `--json` output: GPU name(s), pool
IDs (`gpu0`, `gpu1`, …), PCI Bus IDs, SM architecture, VRAM total/usable,
display vs. headless status, PCIe generation/width, P2P/NVLink links, host RAM,
CPU, CUDA/driver versions, and `runtime_readiness.warnings` (e.g.
`cublas_13_available`, `memlock_limit_mib`, `kernel_p2p_unlocked`). Stop and fix
driver/CUDA problems before continuing if no GPU is reported.

## 5. Phase 2 — Engine Selection & Provisioning

### 5.1 Provision the decoupled router (`llama-swap`) — mandatory

Chassis does **not** silently fall back to a system `llama-swap` on `PATH`
(override only with explicit `--allow-system-llama-swap` if the user asks to
reuse a pre-installed binary). Confirm with the user and install the pinned
confined `llama-swap` binary into `$CHASSIS_HOME/data/bin/pkg/llama-swap/`:

```sh
chassis engine install llama-swap --chassis-home <path> --json
```

### 5.2 Inspect hardware-matched inference engines

List engines matching the probed hardware:

```sh
chassis engine catalog --match-hardware --chassis-home <path> --json
```

Review `ready_to_install`, `runtime_blockers`, `warnings`, `strategy`, and
`estimated_install_mb` in the JSON output before recommending engines. Do not
recommend an engine whose `runtime_blockers` are non-empty (for example,
`strata:basalt` or `strata:basalt-ampere` when `cublas_13_available: false`)
without first warning the user.

Typical recommendations by architecture:
- **Universal (any NVIDIA GPU):** `llama.cpp:baseline` and `strata:baseline`.
- **Ampere (`sm_86`):** `llama.cpp:llamAmpere` and `strata:basalt-ampere`.
- **Blackwell (`sm_120` / `sm_120a`):** `strata:basalt` and `ninfer`.
- **Optional:** `exllamav3` and `vllm:baseline`, plus user forks in
  `config/engines.d/`.

Confirm the chosen engine(s) with the user, then provision and verify each one
step at a time:

```sh
chassis engine install llama.cpp:baseline --chassis-home <path> --json
```

```sh
chassis engine doctor llama.cpp:baseline --chassis-home <path> --json
```

Repeat `engine install` / `engine doctor` for any additional confirmed engine
(e.g. `llama.cpp:llamAmpere`, `strata:basalt`, `strata:basalt-ampere`, `ninfer`,
`exllamav3`, `vllm:baseline`). Do not proceed while any `engine doctor` reports
`healthy: false`.

## 6. Phase 3 — Existing Model Roots & Starter Downloads

### 6.1 Register existing local model roots (zero-copy)

If the user has existing local model directories and wants Chassis to use them
(skip this for a clean-room install), register each directory zero-copy and scan:

```sh
chassis library roots add <models_dir> --chassis-home <path> --json
```

```sh
chassis library scan --chassis-home <path> --json
```

### 6.2 Setting `HF_TOKEN` safely (for gated Hugging Face repos)

Never ask the user to paste a raw token into chat, never place tokens in files
inside the git repository tree, and never echo raw tokens in logs or shell
history. When the user wants to configure `HF_TOKEN`, **give them the terminal
command below to run themselves** (hidden interactive prompt, written directly
to `chmod 0600` `config/secrets.env`):

```sh
# Recommended: user runs this in their own terminal (input is hidden, never touches chat or history)
./chassis secrets set HF_TOKEN --prompt
# Or with explicit CHASSIS_HOME:
chassis secrets set HF_TOKEN --prompt --chassis-home <path>

# Alternatives (non-interactive):
# Import from an existing token file outside the repo (e.g. ~/.cache/huggingface/token)
chassis secrets set HF_TOKEN --from-file ~/.cache/huggingface/token --chassis-home <path> --json
# Pipe from stdin (never echoes the value)
printf '%s' "$HF_TOKEN" | chassis secrets set HF_TOKEN --stdin --chassis-home <path> --json
```

Once the user confirms they ran it, verify presence and masked length (never
prints values) before downloading gated repos:

```sh
chassis secrets status --chassis-home <path> --json
```

### 6.3 Starter model recommendations & downloads

If the user has no local models (or wants a clean-room download), inspect
VRAM/RAM-fit starter tiers first:

```sh
chassis library starters --fit --chassis-home <path> --json
```

Present the candidate repos, files, quants, and approximate sizes. After explicit
user confirmation, download the chosen file:

```sh
chassis library download <repo> --file <glob> --chassis-home <path> --json
```

Then run `chassis library scan --chassis-home <path> --json` if needed to obtain
the new `artifact_id`.

## 7. Phase 4 — Initial Config, Companion Files, Tags & API Role Design

Before tagging any model family or config, **inspect existing tags first and ask the user** — never assume or auto-tag:

```sh
chassis tag list --chassis-home <path> --json
```

Present the existing tags (role tags + custom tags) as options and ask whether the user wants to tag the entire **Model Family** (applied to all current and future configs for that family) or only the individual config (or leave untagged).

Propose hardware-tailored configs (one per model/engine/GPU binding) and API Roles (`chatting`, `coding`, …) in flat `config/roles.yaml`. On multi-GPU rigs, confirm which GPU(s) to bind (for example, preferring a headless GPU like `gpu1` over a display-attached `gpu0`) and pass `--gpu` (repeatable; accepts pool name `gpu1`, PCI Bus ID `0000:0a:00.0`, or GPU UUID).

For **companion files**, place `mmproj`, `drafter`/`dflash`, and `abliteration`/`decensor` GGUFs alongside the model weights (then run `chassis library scan`), import `.jinja` chat templates with `chassis template import <src> --family-id <family_id>`, and always wire companions via first-class CLI flags (`--mmproj`, `--drafter`, `--abliteration`, `--chat-template`) rather than raw `--extra-arg`:

```sh
# Single-GPU default (binds first GPU)
chassis config create <config_id> --artifact <artifact_id> --engine llama.cpp:baseline --n-ctx 8192 --parallel 1 --validate --chassis-home <path> --json

# Explicit GPU placement, KV cache quant, DFlash drafter, abliteration, chat template, and engine overrides
chassis config create <config_id> --artifact <artifact_id> --engine llama.cpp:llamAmpere --gpu gpu1 --n-ctx 131072 --parallel 1 --kv-quant sjkvarn4 --drafter /path/to/dflash.gguf --engine-override spec_type=draft-dflash --abliteration /path/to/decensor.gguf --chat-template <template_id> --validate --chassis-home <path> --json

# Apply user-confirmed tags to a Model Family (syncs to existing & future configs) or a single Config
chassis tag add coding --family <family_id> --chassis-home <path> --json
chassis tag add coding --config <config_id> --chassis-home <path> --json

# Update runtime settings (n_ctx, kv_quant, drafter, abliteration, chat-template, overrides) without hand-editing YAML
chassis config configure <config_id> --kv-quant q8_0:q4_0 --drafter /path/to/dflash.gguf --engine-override spec_type=draft-dflash --validate --chassis-home <path> --json

# Update GPU placement on an existing config without hand-editing YAML
chassis config placement <config_id> --gpu gpu1 --validate --chassis-home <path> --json
```

`--validate` runs the `llama-swap -validate` gate on the compiled
`llama-swap.yaml`. Next, confirm and pin an API Role:

```sh
chassis role set chatting <config_id> --chassis-home <path> --json
```

Repeat `config create` / `role set` one step at a time for any additional configs
and roles. Never hand-edit `configs.d/*.yaml` or `roles.yaml` when a CLI command
exists.

## 8. Phase 5 — Security, Sandboxing & Networking

### Authentication Model (Daemon vs. Router)

Chassis has **two separate HTTP surfaces** with distinct auth rules:

| Surface | Default Address | Auth Mechanism |
| --- | --- | --- |
| **Control-plane daemon** (Web SPA + `/api/v1/*`) | `http://127.0.0.1:8420` | **Option B default (localhost tokenless):** strict `Host`/`Origin` middleware on `127.0.0.1`; `CHASSIS_DAEMON_TOKEN` required only when `--require-local-auth` is set or binding non-locally (`lan`). |
| **Inference router** (`llama-swap`, `/v1/*` + admin API) | `http://127.0.0.1:8080` | **Always authenticated via `config/auth.yaml`** (`sha256:` hashed Bearer keys). By default `config/auth.yaml` includes `CHASSIS_ROUTER_ADMIN_TOKEN` from `config/secrets.env`; you can also mint a dedicated client key via `chassis secrets mint-router-key --chassis-home <path> --json`. |

Confirm the security profile with the user before applying:

```sh
# Option B default: localhost daemon tokenless, sandbox off
chassis security configure --sandbox off --bind localhost --no-require-local-auth --chassis-home <path> --json
```

Variants (confirm with the user first):

```sh
# Require CHASSIS_DAEMON_TOKEN even on localhost
chassis security configure --sandbox off --bind localhost --require-local-auth --chassis-home <path> --json
# LAN: bind 0.0.0.0; CHASSIS_DAEMON_TOKEN is required on mutating /api/v1/* routes
chassis security configure --sandbox off --bind lan --require-local-auth --chassis-home <path> --json
# Tailscale Serve HTTPS instead of a raw LAN bind
chassis security configure --sandbox off --bind tailscale --chassis-home <path> --json
# Linux opt-in sandboxing
chassis security configure --sandbox on --bind localhost --no-require-local-auth --chassis-home <path> --json
```

Trade-offs to explain: Linux `bwrap --unshare-net` adds exactly one local
loopback↔UDS hop (unboxed serving is zero-hop); it blocks outbound network
and `$HOME`/`config/` access but requires unprivileged user namespaces (see
Phase 7). Optionally verify the opt-in `chassis-priv-helper` (power clamping):

```sh
chassis power verify --chassis-home <path> --json
```

## 9. Phase 6 — Calibration Smoke Test & Service Launch

Run each step individually and report its result before proceeding:

1. **Calibration smoke test (1–2 min):**
   ```sh
   chassis bench quick --config <config_id> --calibrate --chassis-home <path> --json
   ```
   In `--json` mode, worker stdout/stderr is redirected to `$CHASSIS_HOME/data/logs/`
   (reported as `log_path` in the JSON payload) so stdout stays strictly valid
   JSON. Check `status`, `calibrated`, `calibrated_capacities_mib`, and any
   `warnings`.

2. **Start the decoupled inference router (`llama-swap`):**
   ```sh
   chassis router start --chassis-home <path> --json
   ```

3. **Start the control-plane daemon:**
   ```sh
   chassis daemon start --chassis-home <path> --json
   ```

4. **Verify health & Web UI URL:**
   ```sh
   chassis daemon status --chassis-home <path> --json
   chassis router status --chassis-home <path> --json
   chassis gui --no-open --chassis-home <path> --json
   ```

5. **Quick Connect verification (inference API):**
   Send a test chat completion to `http://127.0.0.1:8080/v1/chat/completions`
   using a Bearer key from `config/auth.yaml` (e.g. `CHASSIS_ROUTER_ADMIN_TOKEN`
   loaded in a subshell without echoing it, or a client key minted with
   `chassis secrets mint-router-key`):

   ```sh
   curl -sS http://127.0.0.1:8080/v1/chat/completions \
     -H "Authorization: Bearer <ROUTER_API_KEY>" \
     -H "Content-Type: application/json" \
     -d '{"model":"chatting","messages":[{"role":"user","content":"Reply with: chassis ready"}],"max_tokens":400}'
   ```

   > **Reasoning models note:** Reasoning/thinking models (e.g. Qwen-Thinking,
   > Muse-Glimmer) consume output tokens on their reasoning trace before emitting
   > `content`. Always use `max_tokens >= 256` (e.g. `400`) and inspect `usage`
   > as well as `content` so a small token budget does not look like an empty
   > response.

The daemon serves the Web SPA at `http://127.0.0.1:8420` by default; the router
serves OpenAI-compatible completions at `http://127.0.0.1:8080`. Setup is
complete only when `daemon status` reports `running: true` and `healthy: true`,
`router status` reports `running: true`, and the Quick Connect chat completion
succeeds.

## 10. Phase 7 — Troubleshooting & Partial-Setup Resume

Re-run the failed phase (all commands are idempotent) after fixing the cause:

- **`llama-swap` missing / PATH fallback blocked:** Chassis refuses to silently
  use a system `llama-swap` on `PATH`. Run
  `chassis engine install llama-swap --chassis-home <path> --json` to provision
  a confined binary (or pass `--allow-system-llama-swap` only if explicitly
  requested by the user).
- **Wrong `CHASSIS_HOME` or external binary leakage:** Run
  `chassis info --json` and `chassis doctor env --json` to verify the active
  home, `.chassis-home` pointer, confined cache variables, and any external
  binaries on `PATH`. Prefer `./chassis ...` (or `.\chassis.ps1 ...`) generated
  by `setup.sh` / `setup.ps1`.
- **`CHASSIS_HOME` inside a git repository:** Ensure `/config/`, `/data/`,
  `.chassis-home`, `/chassis`, and `/chassis.ps1` are in `.gitignore` before
  running `git status` or `git add` so `config/secrets.env` is never staged.
- **Router `401 unauthorized` on `127.0.0.1:8080`:** Localhost tokenless
  (Option B) applies to the daemon (`:8420`), not `llama-swap` (`:8080`). Pass
  `Authorization: Bearer <token>` using `CHASSIS_ROUTER_ADMIN_TOKEN` (from
  `config/secrets.env`) or mint a client key with
  `chassis secrets mint-router-key --chassis-home <path> --json`.
- **`HF_TOKEN` missing or gated repo 401/403:** Store it via
  `chassis secrets set HF_TOKEN --stdin` or `--from-file <path>` (never in a
  file inside the repo), and confirm with `chassis secrets status --json`.
- **Multi-GPU config bound to wrong GPU:** Use
  `chassis config placement <config_id> --gpu <pool|pci_bus_id|gpu_uuid> --validate --chassis-home <path> --json`
  instead of hand-editing `config/configs.d/<config_id>.yaml`.
- **`bench quick --json` worker logs:** Worker output is written to the
  `log_path` reported in the JSON response (`$CHASSIS_HOME/data/logs/bench_*.log`)
  so stdout remains valid JSON. Inspect that file if a trial fails.
- **Quantized V cache + `--flash-attn off`:** `llama.cpp` requires flash
  attention when V cache is quantized (`q8_0`, `q4_0`, etc.). Chassis preflights
  and skips `--flash-attn off` trials automatically when V cache is quantized,
  reporting them in `warnings`.
- **CUDA 13 libs for `strata:basalt` / `strata:basalt-ampere`:** install CUDA 13
  `cuBLAS` runtime libraries (`libcublas.so.13`), then re-run
  `chassis engine doctor strata:basalt --chassis-home <path> --json`.
- **Ubuntu/Debian AppArmor `bwrap`:** user namespaces may be blocked; allow
  unprivileged user namespaces (`kernel.apparmor_restrict_unprivileged_userns=0`
  or the distro AppArmor profile), then re-run Phase 5 with `--sandbox on`.
- **Windows WDDM spillover:** display-attached GPUs lose VRAM headroom under
  WDDM; prefer headless GPUs (`--gpu gpu1`) or reduce `--n-ctx` / `--parallel`,
  then re-run `chassis bench quick --config <config_id> --calibrate --chassis-home <path> --json`.
- **`llama-swap -validate` failures:** re-run
  `chassis config create <config_id> --artifact <artifact_id> --engine llama.cpp:baseline --validate --chassis-home <path> --json`
  and fix the reported duplicate alias / missing `cmd` before
  `chassis router start --chassis-home <path> --json`.
- **`recovery_journal.json`:** inspect `config/recovery_journal.json` under
  `CHASSIS_HOME` after a crash; daemon boot replays it (reaps
  `ephemeral_workers`, restores power limits and `auth.yaml`, resumes paused
  configs, expires stale leases). Clear it only after confirming the daemon is
  stopped.
- **Stale daemon/router:** `chassis daemon stop --chassis-home <path> --json`
  and `chassis router stop --chassis-home <path> --json`, then resume from
  Phase 6.
