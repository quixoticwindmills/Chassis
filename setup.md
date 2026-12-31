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
   `chassis doctor env --json`,     `chassis hardware probe --chassis-home <path> --json` (no `--save` until
    Phase 1.8),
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

### Phase 0.5 — Toolchain Audit (before `setup.sh` / `setup.ps1`)

Run this audit **before** `setup.sh` / `setup.ps1`. Audit **one tool at a time**
in the order below; for each tool, in sequence: (1) announce the tool and why
Chassis needs it, (2) detect it with `command -v <tool>` followed by
`<tool> --version` (shell detection only — do not install anything yet),
(3) if missing, state the defer cost and ask the user to **install** or
**defer**, (4) if install, run the guided install, (5) re-verify that single
tool with `command -v` + `--version`, and only then (6) move to the next tool.
A still-missing tool at the end of setup is the deferral record — record it
and continue; Phase 7 resumes any deferred tool. Windows/macOS branches skip
Linux-only rows and use `winget` / `brew` equivalents.

| Order | Tool | Required? | Why Chassis needs it / defer cost |
| --- | --- | --- | --- |
| 1 | Python 3.12+ | Required — **hard stop** | Runs Chassis itself. No auto-install: if missing or < 3.12, stop and have the user install Python 3.12+ (`winget install Python.Python.3.12` on Windows, `brew install python@3.12` on macOS, distro package on Linux), then re-verify. |
| 2 | `uv` | Recommended | Bootstraps `.venv` and installs Chassis editable in `setup.sh` / `setup.ps1`. Defer → `setup.sh` falls back to system `python3` + `pip` (and `vllm` / `exllamav3` stay blocked). Guided install: Astral installer `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Linux/macOS) or `winget install astral-sh.uv` (Windows). |
| 3 | `git` | Required | Clones/provisions engine sources and patch+build repos. Defer → source-build engines are blocked. Guided install: `winget install Git.Git` (Windows), `brew install git` (macOS), distro package (Linux). |
| 4 | `cmake` | Required for source builds | Builds engines from source. Defer → only prebuilt/release engines are available. Guided install: `winget install Kitware.CMake`, `brew install cmake`, distro package. |
| 5 | `go` | Optional | Only a fallback for source-building `llama-swap`. Defer → use the pinned prebuilt `llama-swap` release (Phase 2 default); no consequence unless source-building the router. Guided install: `winget install Go.Go`, `brew install go`. |
| 6 | `npm` / Node | Optional | Builds the Web SPA. Defer → use the prebuilt SPA in `src/chassis/web/dist/`; do not rebuild `web/`. Guided install: `winget install OpenJS.NodeJS.LTS` (Windows), `brew install node` (macOS). |
| 7 | `bwrap` | Optional, Linux only | Enables the opt-in `--sandbox on` (`linux_bwrap_offline`) worker sandbox. Defer → run unboxed (`--sandbox off`); sandbox stays unavailable until installed. Linux only: distro package (`apt install bubblewrap`, `dnf install bubblewrap`, `pacman -S bubblewrap`); skip on Windows/macOS. |
| 8 | `nvcc` | Optional | CUDA toolkit compiler for CUDA builds. Defer → prebuilt engines only; no CUDA source builds. Linux: install the CUDA toolkit (distro / NVIDIA runfile); Windows: NVIDIA CUDA Toolkit installer; skip on macOS (no `nvcc`). |
| 9 | `cargo` | Detect-only | Rust toolchain. **Do not offer to install it** — only record whether `command -v cargo` succeeds and note the result for Phase 1.6 re-verification. |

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

Initialize (or re-confirm) the workspace:

```sh
chassis init --workspace-only --chassis-home <path> --json
```

Then probe hardware **without `--save` first**:

```sh
chassis hardware probe --chassis-home <path> --json
```

Do **not** run `hardware probe --save` until every 1.x decision below is made;
`hardware probe --save --chassis-home <path> --json` is the final step of
Phase 1.8. For each sub-step 1.1–1.8, follow the same flowchart: (1)
summarize the relevant JSON evidence in a table, (2) if **OK**, confirm it
with the user and move on, (3) if **not OK**, offer (a) guided setup, (b)
defer with the stated consequence, or (c) stop, and (4) re-probe
(`chassis hardware probe --chassis-home <path> --json`, no `--save`) after
any fix before moving on. A check left failing is the deferral record — no
separate deferral state is stored.

### 1.1 GPUs & driver

Evidence: `gpus[]` (name, pool, PCI Bus ID, SM architecture, VRAM
total/usable, display vs. headless, PCIe generation/width), `driver_version`,
`cuda_version`. **Hard stop — no defer:** no GPU reported, or a driver older
than R550, stops setup. Guided fix: upgrade the NVIDIA driver (Windows:
NVIDIA driver installer; Linux: distro NVIDIA package, ensuring kernel
headers and DKMS are installed first — `dkms` plus `linux-headers-$(uname -r)`
on Debian/Ubuntu, the matching kernel-devel package on RHEL/Fedora — then
reboot), then re-probe. Do not continue on an R550-or-older driver.

### 1.2 Kernel unlock (multi-GPU, Linux only)

Skip unless ≥ 2 GPUs on Linux. Evidence:
`runtime_readiness.kernel_p2p_unlocked`, `kernel_module_type`, `p2p_ready`.
Guided fix: install the patched open-gpu-kernel-modules (DKMS) so P2P BAR1 is
unlocked, reboot, and re-probe. Defer → P2P is auto-gated: `p2p_ready` stays
false and multi-GPU features that require P2P are disabled automatically.

### 1.3 ReBAR per GPU

Evidence: per-GPU `bar1_total_mib` and `rebar_enabled` (only judge a GPU when
BAR1 is reported). Guided fix: enable **Above 4G Decoding** and **ReBAR /
Resizable BAR** in BIOS/UEFI for each failing GPU, reboot, and re-probe.
Defer → slower P2P and host transfers (MoE/embedding host mapping).

### 1.4 P2P links

Evidence: `p2p_links[]` (`status`, `p2p_read_supported` /
`p2p_write_supported`, `topology_level`, `nvlink_supported`) and `p2p_ready`.
Give topology-dependent guidance: prefer NVLink/`SYS` topology where the
platform supports it, check PCIe/NVLink cabling and slot placement, and
re-probe after any change (including after 1.2/1.3 fixes). Defer → P2P is
auto-gated exactly as in 1.2; single-GPU and per-GPU serving still work.

### 1.5 Persistence mode & memlock (Linux only)

Skip on Windows/macOS. Evidence: per-GPU `persistence_mode` and
`runtime_readiness.memlock_unlimited` / `memlock_limit_mib`. Guided fix:
enable persistence with `nvidia-persistenced` (systemd) or `nvidia-smi -pm 1`,
and raise `memlock` in `/etc/security/limits.conf` to at least 1 GiB
(`* soft memlock 1048576` / `* hard memlock 1048576`), then re-probe.
Defer → cold-start latency and power-cap resets, and host-RAM pinning falls
back to slower mmap for MoE/embedding offload.

### 1.6 cuBLAS 13 / glibc / AVX2 decision

Evidence: `runtime_readiness.cublas_13_available`, `glibc_version`,
`cpu.simd_flags` (AVX2), plus an authoritative re-verification of every
Phase 0.5 tool from `runtime_readiness` (`uv_available`, `git_available`,
`cmake_available`, `go_available`, `cargo_available`, `bwrap_available`,
`nvcc_version`). Decide explicitly: cuBLAS 13 missing → `strata:basalt` /
`strata:basalt-ampere` are blocked (defer them, use `llama.cpp` / `strata:baseline`);
glibc < 2.38 → Basalt-Ampere needs a source build; no AVX2 → Basalt /
Basalt-Ampere are blocked. Confirm the decision with the user before Phase 2.

### 1.7 Power-limiting decision

Decide **enable** or **defer** (Linux only; on Windows power limiting is
unavailable). Explain the trade-off: disabled is zero-sudo telemetry only;
enabling uses a SHA-256-pinned root helper (`chassis-priv-helper`) granted
via a minimal `/etc/sudoers.d/chassis` snippet — reversible with
`chassis power disable`, and baselines are restored on crash via the
recovery journal. If enabling, confirm the seeded **Silent (65%) /
Balanced (80%) / Max Perf (100%)** wattages derived from probe bounds
(`power_default_w`, clamped to NVML min/max per PCI Bus ID) and ask for an
optional PSU cap (`--psu-cap <W>`). Record the decision for Phases 5–6;
deferring leaves `power_enabled: false`.

### 1.8 Headroom/reserve defaults

Confirm the defaults from `SettingsConfig`: display-GPU headroom **1024 MiB**,
headless-GPU headroom **256 MiB**, and host-RAM reserve **4 GiB**
(`host_ram_reserve_mib: 4096`). Adjust only if the user asks. Then, with all
decisions made, save the probe:

```sh
chassis hardware probe --save --chassis-home <path> --json
```

Present a final summary table from the saved `--json` output: GPU name(s),
pool IDs (`gpu0`, `gpu1`, …), PCI Bus IDs, SM architecture, VRAM
total/usable, display vs. headless status, PCIe generation/width, P2P/NVLink
links, host RAM, CPU, CUDA/driver versions, `runtime_readiness.warnings`, and
any deferred checks.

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
Phase 7). If `bwrap` was deferred in Phase 0.5 and `--sandbox on` was chosen,
revisit the `bwrap` install decision now (install it, or fall back to
`--sandbox off`); see Phase 7 for AppArmor/user-namespace fixes.

After `chassis security configure`, verify the opt-in `chassis-priv-helper`
(power clamping):

```sh
chassis power verify --chassis-home <path> --json
```

If Phase 1.7 said **enable** and verify fails, walk the remediation printed
in the JSON `remediation` array as guided manual `sudo` steps (never run
them silently): install the helper root-owned with mode `0755` into its
`/usr/local/libexec/chassis/` path, install the sudoers snippet
(`chassis power sudoers --helper-path <path>`, mode `0440` into
`/etc/sudoers.d/chassis`, e.g. via a temp file + `sudo install`), then
re-run `chassis power verify --chassis-home <path> --json` until `ok: true`.
If Phase 1.7 said defer, record the failure and continue — power limiting
stays disabled until Phase 1.7/Phase 5 are revisited.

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

   4. **Enable power limiting (only if Phase 1.7 said enable):** via the
      daemon-API-first CLI (hot-reloads through the daemon; falls back to a
      direct `settings.json` write when the daemon is unreachable), then
      verify by daemon settings read-back:
      ```sh
      chassis power enable --chassis-home <path> --json
      # Add --psu-cap <W> if Phase 1.7 confirmed a PSU cap.
      curl -sS http://127.0.0.1:8420/api/v1/settings | grep -E 'power_enabled|power_psu_cap_w|power_profiles'
      ```
      Confirm `power_enabled: true` and the seeded Silent/Balanced/Max Perf
      profiles in the read-back. If Phase 1.7 said defer, skip this step.

   5. **Verify health & Web UI URL:**
   ```sh
   chassis daemon status --chassis-home <path> --json
   chassis router status --chassis-home <path> --json
   chassis gui --no-open --chassis-home <path> --json
   ```

   6. **Quick Connect verification (inference API):**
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

Re-run the failed phase (all commands are idempotent) after fixing the cause.
Deferred checks resume by re-running their Phase 0.5 / Phase 1.x step, then
re-probing and re-saving:

- **Deferred Phase 0.5 tool (e.g. `uv`, `git`, `cmake`, `go`, `npm`, `bwrap`,
  `nvcc`):** re-run Phase 0.5 for that single tool (announce → `command -v` +
  `--version` → install/defer → re-verify), then re-run Phase 1.6 to
  re-verify all tools from `runtime_readiness` and re-save with
  `chassis hardware probe --save --chassis-home <path> --json`.
- **Kernel P2P unlock deferred (Phase 1.2):** install the patched
  open-gpu-kernel-modules (DKMS), reboot, then re-run Phase 1.2 and
  `chassis hardware probe --save --chassis-home <path> --json`.
- **ReBAR disabled (Phase 1.3):** enable Above 4G Decoding + ReBAR in
  BIOS/UEFI, reboot, then re-run Phase 1.3 and
  `chassis hardware probe --save --chassis-home <path> --json`.
- **Persistence mode / memlock not OK (Phase 1.5):** enable
  `nvidia-persistenced` / `nvidia-smi -pm 1` and raise `memlock` to ≥ 1 GiB
  in `/etc/security/limits.conf`, then re-run Phase 1.5 and
  `chassis hardware probe --save --chassis-home <path> --json`.
- **cuBLAS 13 missing (Phase 1.6):** install the CUDA 13 `cuBLAS` runtime
  libraries (`libcublas.so.13`), then re-run Phase 1.6 and
  `chassis hardware probe --save --chassis-home <path> --json`.
- **Power helper failing (Phases 1.7 / 5):** re-run Phase 5's guided
  remediation (root-owned helper `0755`, sudoers snippet, re-verify with
  `chassis power verify --chassis-home <path> --json`), then re-run Phase 1.7
  and `chassis power enable --chassis-home <path> --json` once verify passes.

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
