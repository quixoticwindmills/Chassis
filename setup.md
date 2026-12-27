# Chassis — Agent-Driven Setup Playbook

## 1. Purpose & When to Use

This is the canonical playbook for AI coding agents (Claude Code, Codex, Cursor,
Gemini CLI, and similar tools) to interactively guide a user through Chassis
setup. It is a flexible alternative to the interactive `chassis init` wizard:
the agent runs the atomic `--json` CLI primitives one phase at a time, shows
the user a summary of each read-only inspection, confirms choices before any
mutation or multi-GB download, and only then applies the next phase.

Use this playbook for a fresh install, a re-provision after a hardware change,
or a partial-setup resume (see Phase 7). For the one-shot interactive wizard,
run `chassis init` instead; for the full specification see
[docs/SPEC.md](docs/SPEC.md), and for the build/verification plan see
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## 2. Agent Operating Rules

- **Read-only `--json` first.** Run inspection commands with `--json` (e.g.
  `chassis hardware probe --save --chassis-home <path> --json`,
  `chassis engine catalog --match-hardware --chassis-home <path> --json`,
  `chassis library scan --chassis-home <path> --json`) and present a summary
  table before mutating files or downloading weights.
- **Confirm before mutating.** Confirm with the user before `chassis init`,
  `chassis engine install`, `chassis library download`, `chassis slot create`,
  `chassis security configure`, and any `sudo` / `chassis power verify`
  remediation.
- **Never echo secrets.** Never print `config/secrets.env`, `config/auth.yaml`,
  `CHASSIS_ROUTER_ADMIN_TOKEN`, `CHASSIS_DAEMON_TOKEN`, or a raw `HF_TOKEN`
  (or any other token) in chat, logs, or shell history. Refer to them by name
  only, and mask values as `***` when a value must be shown.
- **Respect environment variables.** Honour `CHASSIS_HOME` when set, and
  always export `UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"` and
  `UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"` before invoking `uv`. Never
  install Python packages or `uv` caches outside `$CHASSIS_HOME`.
- **Never skip gates.** Never bypass `chassis engine doctor <id> --chassis-home <path> --json`
  or the `llama-swap -validate` gate (run automatically by
  `chassis slot create ... --validate` and `chassis router start --chassis-home <path> --json`).
  A non-zero exit code from either gate stops setup until fixed.
- **Idempotency.** Every command below is idempotent: re-running a phase after
  a failure is safe. Prefer re-running the failed phase over editing YAML by
  hand.

## 3. Phase 0 — Environment & Repo Bootstrap

Detect the OS, then verify prerequisites before touching `CHASSIS_HOME`:

| Check | Linux | Windows |
| --- | --- | --- |
| Python 3.12+ | `python3 --version` | `python --version` |
| `uv` | `uv --version` | `uv --version` |
| `npm` (Web SPA) | `npm --version` | `npm --version` |
| NVIDIA driver | `nvidia-smi` | `nvidia-smi` |

Confirm `CHASSIS_HOME` with the user (default: `$HOME/.local/share/chassis`
on Linux, `%USERPROFILE%\.local\share\chassis` on Windows). Then bootstrap
the repository and create the workspace without launching the wizard:

```sh
# Linux / macOS
./setup.sh --no-wizard --chassis-home <path>
```

```powershell
# Windows PowerShell 5.1+ / 7+
.\setup.ps1 -NoWizard -ChassisHome <path>
```

`setup.sh` / `setup.ps1` export `UV_PYTHON_INSTALL_DIR` and `UV_CACHE_DIR`
under `$CHASSIS_HOME`, create `.venv`, install Chassis editable, build the Web
SPA if `npm` is available, and finally run
`chassis init --workspace-only --home <path> --json`. Add `--no-hf` /
`-NoHf` to skip the Hugging Face extras. Verify the result:

```sh
chassis init --workspace-only --home <path> --json
```

## 4. Phase 1 — Workspace Initialization & Hardware Discovery

Initialize (or re-confirm) the workspace, then probe hardware and save the
result to `config/hardware.json`:

```sh
chassis init --workspace-only --home <path> --json
chassis hardware probe --save --chassis-home <path> --json
```

Present a summary table to the user from the `--json` output: GPU name(s),
SM architecture, VRAM total/usable, PCIe generation/width, P2P/NVLink links,
host RAM, CPU, and CUDA/driver versions. Stop and fix driver/CUDA problems
before continuing if no GPU is reported.

## 5. Phase 2 — Engine Selection & Provisioning

List only engines that match the probed hardware:

```sh
chassis engine catalog --match-hardware --chassis-home <path> --json
```

Highlight the recommendations for the detected architecture:

- **Universal (any NVIDIA GPU):** `llama.cpp:baseline` and `strata:baseline`.
- **Ampere (`sm_86`):** `llama.cpp:llamAmpere` and `strata:basalt-ampere`.
- **Blackwell (`sm_120` / `sm_120a`):** `strata:basalt` and `ninfer`.
- **Optional:** `exllamav3` and `vllm:baseline`, plus user forks in
  `config/engines.d/`.

Confirm the chosen engine(s) with the user, then provision and verify each:

```sh
chassis engine install llama.cpp:baseline --chassis-home <path> --json
chassis engine doctor llama.cpp:baseline --chassis-home <path> --json
```

Repeat `engine install` / `engine doctor` for every additional engine
(e.g. `strata:basalt`, `strata:basalt-ampere`, `ninfer`, `exllamav3`,
`vllm:baseline`). Do not proceed while any `engine doctor` reports
`healthy: false`.

## 6. Phase 3 — Existing Model Roots & Starter Downloads

Register existing model directories zero-copy (no copying weights), then scan:

```sh
chassis library roots add <models_dir> --chassis-home <path> --json
chassis library scan --chassis-home <path> --json
```

If the user has no local models, show VRAM/RAM-fit starter tiers and download
a confirmed choice (set `HF_TOKEN` in `config/secrets.env` first if the repo
is gated — never echo the token):

```sh
chassis library starters --fit --chassis-home <path> --json
chassis library download <repo> --file <glob> --chassis-home <path> --json
```

## 7. Phase 4 — Initial Slot, VirtualAlias & RoleAlias Design

Propose hardware-tailored slots (one per model/engine/GPU binding) and
RoleAliases (`chatting`, `coder`, …) that resolve through VirtualAliases to
slots. Create the first slot and bind a role to it:

```sh
chassis slot create <slot_id> --artifact <artifact_id> --engine llama.cpp:baseline --n-ctx 8192 --parallel 1 --validate --chassis-home <path> --json
chassis role set chatting <slot_id> --chassis-home <path> --json
```

`--validate` runs the `llama-swap -validate` gate on the compiled
`llama-swap.yaml`. Repeat `slot create` / `role set` for additional slots and
roles. Never hand-edit `slots.d/*.yaml` or `roles.yaml` when a CLI command
exists.

## 8. Phase 5 — Security, Sandboxing & Networking

Default (Option B): localhost is tokenless — `127.0.0.1` relies on strict
`Host`/`Origin` middleware, so local browser bookmarks stay frictionless.
Only require a token when binding non-locally or when the user opts in:

```sh
# Option B default: localhost, tokenless, sandbox off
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
and `$HOME`/`config/` access but requires user namespaces (see Phase 7).
Optionally verify the opt-in `chassis-priv-helper` (power clamping):

```sh
chassis power verify --chassis-home <path> --json
```

## 9. Phase 6 — Calibration Smoke Test & Service Launch

Run the 1–2 minute calibration smoke test for the first slot, then start the
decoupled router and the control-plane daemon:

```sh
chassis bench quick --slot <slot_id> --calibrate --chassis-home <path> --json
chassis router start --chassis-home <path> --json
chassis daemon start --chassis-home <path> --json
```

Verify health and report the Web UI URL and Quick Connect snippet:

```sh
chassis daemon status --chassis-home <path> --json
chassis router status --chassis-home <path> --json
chassis gui --no-open --chassis-home <path> --json
```

The daemon serves the Web SPA at `http://127.0.0.1:8420` by default; the
router serves OpenAI-compatible completions at `http://127.0.0.1:8080`.
Setup is complete only when `daemon status` reports `running: true` and
`healthy: true` and a Quick Connect chat completion succeeds.

## 10. Phase 7 — Troubleshooting & Partial-Setup Resume

Re-run the failed phase (all commands are idempotent) after fixing the cause:

- **CUDA 13 libs for `strata:basalt`:** install CUDA 13 `cuBLAS` runtime
  libraries, then re-run `chassis engine doctor strata:basalt --chassis-home <path> --json`.
- **Ubuntu/Debian AppArmor `bwrap`:** user namespaces may be blocked; allow
  unprivileged user namespaces (`kernel.apparmor_restrict_unprivileged_userns=0`
  or the distro AppArmor profile), then re-run Phase 5 with `--sandbox on`.
- **Windows WDDM spillover:** display-attached GPUs lose VRAM headroom under
  WDDM; prefer headless GPUs or reduce `--n-ctx` / `--parallel`, then re-run
  `chassis bench quick --slot <slot_id> --calibrate --chassis-home <path> --json`.
- **`llama-swap -validate` failures:** re-run
  `chassis slot create <slot_id> --artifact <artifact_id> --engine llama.cpp:baseline --validate --chassis-home <path> --json`
  and fix the reported duplicate alias / missing `cmd` before
  `chassis router start --chassis-home <path> --json`.
- **`recovery_journal.json`:** inspect
  `config/recovery_journal.json` under `CHASSIS_HOME` after a crash; daemon
  boot replays it (reaps `ephemeral_workers`, restores power limits and
  `auth.yaml`, resumes paused slots, expires stale leases). Clear it only
  after confirming the daemon is stopped.
- **Stale daemon/router:** `chassis daemon stop --chassis-home <path> --json`
  and `chassis router stop --chassis-home <path> --json`, then resume
  from Phase 6.
