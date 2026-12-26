# Chassis Upstream Update & Assessment Playbook (`UPDATE_GUIDE.md`)

This guide is structured for both **human maintainers** and **coding agents** updating Chassis's pinned router (`llama-swap`) or inference engine binaries/venvs (`llama.cpp`, `llamAmpere`, `vLLM`, `Strata`, `Basalt`, `NInfer`, `ExLlamaV3 / TabbyAPI`, and custom forks in `config/engines.d/`).

---

## Core Invariants (Never Violate)

1. **Confined Versioned Storage:** All versioned native binaries live under `$CHASSIS_HOME/data/bin/pkg/<component>/<version>/` and Python venv engines live under `$CHASSIS_HOME/data/venvs/<component>/<version>/`, resolved directly from `config/upstream.lock.json` (`active_version` + `install_dir` + `binary_relpath`).
2. **Never Mutate Live State During Assessment:** `chassis update assess` stages candidate downloads into `data/bin/pkg/<component>/<candidate_version>/` without editing `upstream.lock.json` or live `llama-swap.yaml`.
3. **Router Restart Boundary:** Promoting an inference engine **never** restarts the sibling `llama-swap` process. Only `chassis update promote llama-swap` (or `rollback llama-swap`) restarts `llama-swap`.
4. **Always Verify SHA-256:** Every staged archive or binary must pass SHA-256 verification before extraction.

---

## Tracked Upstream Repositories

| Component ID | Upstream Repo | Launch Model | Native Doctor / Validate |
| --- | --- | --- | --- |
| `llama-swap` | `mostlygeek/llama-swap` (`v286` verified) | Decoupled sibling (`-watch-config`) | `llama-swap -config <tmp> -validate` (`authFile` `settings.path` + explicit grants, `capacity.pools`, `evict_cost`, `cmdStop` wait) + ephemeral contract canary |
| `llama.cpp:baseline` | `ggml-org/llama.cpp` | CLI flags (`llama-server`) | `--help` flag diff + OpenAI/Anthropic SSE + sanity canary |
| `llama.cpp:llamAmpere` | `JakeATX/llamAmpere` (`v0.9.3` verified) | CLI flags (`llama-server`, `sm_86`) | `--help` flag diff (`--preset`, `--moe-ram-mib`, `--sjkvarn-body-type`, `--spec-draft-n-min-adaptive`, `--draft-temp-scale`, `--embd-gpu`/`--embd-host`, `--moe-cache-prior*`, `--agent-loop-warn`/`--agent-loop-block`) + canary |
| `vllm:baseline` | `vllm-project/vllm` | Confined `uv` venv (`python -m vllm.entrypoints.openai.api_server`, `sm_80+`) | `--help` flag diff + `/health` + OpenAI SSE + canary |
| `strata:baseline` | `niko1221/strata` | Synthesized `engine_config.json` | `serve --help` + JSON schema + canary |
| `strata:basalt` | `jesdga95/basalt` (`v0.10.0` schema) | Synthesized `engine_config.json` (`sm_120`, OpenAI + Anthropic) | `basalt doctor` + CUDA 13 `cuBLAS` check + strict `basalt_config.schema.json` + canary |
| `strata:basalt-ampere` | `dunkman/Basalt-Ampere` (`v0.10.0-ampere.2` verified) | Synthesized `engine_config.json` (`sm_86` / `sm_80`, OpenAI + Anthropic) | `basalt doctor` + CUDA 13 `cuBLAS` check + strict `basalt_config.schema.json` (`k8v4`/`k8v5`/`nvfp4` KV) + canary |
| `ninfer:official` / `community` | NInfer (`ninfer-serve`) | Synthesized `engine_config.toml` | `--help` + TOML schema + canary |
| `exllamav3:tabbyapi` | ExLlamaV3 / TabbyAPI | Confined `uv` venv + `config.yml` | Venv health + `/v1/models` + `useModelName` check |

---

## Step-by-Step Procedure (Human or Coding Agent)

### 1. Stage & Assess Candidate Release

```bash
chassis update assess <component> \
  --version <candidate_version> \
  --source <release_url_or_local_archive> \
  --binary-relpath <relpath_inside_pkg> \
  --sha256 <expected_sha256> \
  --slot <optional_canary_slot_id>
```

Inspect the emitted JSON and Markdown reports under `$CHASSIS_HOME/data/logs/updates/<component>_<version>.assessment.{json,md}`:

- **`verdict: "pass"`** — All `doctor`, CLI flag diff, schema validation, SSE streaming, sanity gate, and baseline throughput checks succeeded. Proceed to Step 3.
- **`verdict: "warn"`** — Non-breaking flags were removed or decode throughput regressed >10% vs SQLite baseline. Review warnings before promoting.
- **`verdict: "fail"`** — One or more breaking contracts failed. Proceed to Step 2.

### 2. Adapting Breaking Upstream Flag / Schema Diffs (Coding-Agent Loop)

When `assess` reports `verdict: "fail"` — or before promoting any major upstream release:

1. **Inspect upstream source & schema directly (don't rely on prose release notes or mocks alone):**
   - For **`llama-swap`**: diff upstream `docs/config.example.yaml` and `docs/kb/guides/api-integration/api-keys-and-auth.md`. Always run the **real** staged `llama-swap -config <tmp> -validate` binary against a full Chassis-compiled config (including `authFile`, `capacity.pools`, `evict_cost`, `profiles`, `setParamsByID`, `stripParams`, and `hooks.on_startup`).
   - For **`llama.cpp` / `llamAmpere`**: inspect upstream `src/llama-arch.cpp` (for exact GGUF `general.architecture` strings) and `common/arg.cpp` (or `--help`) for exact CLI flags, new KV cache types, and environment variables.
   - Check for **lifecycle/persistence changes** (e.g., `llama-swap v285` persistent pause state requiring `recovery_journal.json` boot replay, or `v286` waiting on `cmdStop`).
2. Read `flag_diff.breaking_removed_flags` and `flag_diff.added_flags` in the assessment JSON report.
3. Locate and update the corresponding declarative engine manifest, compiler, or test double:
   - Built-in engine manifests → `src/chassis/engines/builtins/<family>/<variant>.yaml` (or user/agent overrides in `$CHASSIS_HOME/config/engines.d/`)
   - Router component manifest → `src/chassis/engines/builtins/components/llama-swap.yaml`
   - `llama-swap` compiler & auth → `src/chassis/router/compiler.py`, `src/chassis/core/secrets.py`
   - **KV cache estimator sync:** If an engine adds new KV quant types (e.g., `sjkvarn4..8`), add their aliases and bits-per-element to `memory.kv_aliases` and `memory.kv_bits_per_element` in that engine's YAML manifest so analytical `n_ctx` seeding and the Web UI Memory Simulator stay in sync automatically.
   - **Test-double parity:** Update `tests/fakes/fake_llama_swap.py` whenever `llama-swap` changes accepted/rejected config keys or `authFile` grants so offline CI unit tests stay faithful to the real binary.
   - Validate any modified manifest with `chassis engine validate <path>`.
4. Run the unified adapter contract suite and router compiler tests:
   ```bash
   pytest tests/contract/test_all_adapters.py tests/contract/test_adapter_llama_cpp.py tests/unit/test_router_compiler.py tests/unit/test_secrets_recovery.py tests/integration/test_update_canary.py
   ```
5. Re-run `chassis update assess` until `verdict` is `"pass"`.

### 3. Atomic Promotion

```bash
chassis update promote <component> --version <candidate_version>
```

This atomically updates `config/upstream.lock.json` (`previous_version` ← old `active_version`, `active_version` ← `<candidate_version>`), recompiles and validates `llama-swap.yaml`, and restarts `llama-swap` **only** if `<component> == "llama-swap"`.

### 4. Instant 1-Command Rollback

If an issue is discovered after promotion:

```bash
chassis update rollback <component>
```

Reverts `active_version` to `previous_version` atomically with zero re-download required.
