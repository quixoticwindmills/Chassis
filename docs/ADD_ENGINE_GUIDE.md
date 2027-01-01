# Adding & Tuning a Declarative Engine

Chassis models every inference engine and fork as a self-contained YAML manifest validated against `EngineManifest`. Adding a fork (like `ik_llama.cpp`) or a brand-new engine rarely requires touching Python or TypeScript.

---

## 1. Inspect the Schema

Export the live JSON Schema (or point your YAML LSP at the bundled copy at `docs/engine_manifest.schema.json`):

```bash
./chassis engine schema
./chassis engine schema --out docs/engine_manifest.schema.json
```

List all currently resolved engines and check hardware match status:

```bash
./chassis engine list
./chassis engine list --json
```

---

## 2. Scaffold a Fork vs. Author a New Engine

### Forking an existing engine (`extends:`)

To extend an existing engine (e.g., `llama.cpp:baseline`):

```bash
./chassis engine fork llama.cpp:baseline ik_llama \
  --repo ikawrakow/ik_llama.cpp \
  --display-name "ik_llama.cpp"
```

This creates `$CHASSIS_HOME/config/engines.d/llama.cpp/ik_llama.yaml` with `extends: "llama.cpp:baseline"`, `tier: "user"`, and `default_on_match: false`, and validates it immediately.

### Authoring a new engine from scratch

Create a YAML file anywhere under `$CHASSIS_HOME/config/engines.d/` (flat `engines.d/sglang.yaml` or nested `engines.d/sglang/baseline.yaml`—manifests are keyed strictly by `id`). Duplicate `id` values across files in `engines.d/` raise a `ManifestLoadError`.

`family` and `variant` are derived automatically from `id` (`"<family>:<variant>"`).

---

## 3. Inheritance & Merge Rules

When a manifest sets `extends: "<parent_id>"`:

- **Cycles** are detected and rejected before registration.
- **Mappings (`dict`)**: Deep-merged recursively. Setting a key to `null` deletes the inherited key.
- **Keyed lists** (`tuning_knobs` by `name`, `accepts` by `format`, `quality_shortcut_rules` by `id`): Merged by key. To drop an inherited entry:
  ```yaml
  quality_shortcut_rules:
    - id: "nvfp4_intrinsic"
      remove: true
  ```
- **Plain lists** (`base_args`, `os`, `sm_in`, `quants_deny`, `doctor_commands`): Replaced wholesale by default. To append instead:
  ```yaml
  base_args:
    $append: ["--flash-attn", "on"]
  ```

---

## 4. Sandboxed Expression Filters & `$merge`

`launch.config_file.template`, `when:` guards, and flag templates are evaluated inside a restricted Jinja2 `ImmutableSandboxedEnvironment` that returns native Python/JSON types (never `eval()`).

Common null-safe filters:

| Filter | Purpose |
| --- | --- |
| `opt_int` (alias `int_or_none`) | Cast to `int`, or return `None` when absent/empty |
| `opt_float` (alias `float_or_none`) | Cast to `float`, or return `None` when absent/empty |
| `opt_str` (alias `str_or_none`) | Cast to `str`, or return `None` when absent |
| `int_or_default(4096)` | Cast to `int`, map `true` to default, map `false`/absent to `None` |
| `in_set([...])` | Return value if in allowed set, else `None` |
| `round_down_256` | Round down to a multiple of 256 (minimum 256) |
| `default(val)` (alias `d`) | Replace `None`/undefined without clobbering `0` or `False` |
| `path_parent` / `path_name` | Extract resolved parent directory or filename |

Inside `config_file.template` mappings, use `$merge: "{{overrides.engine}}"` to merge user-supplied dictionaries into the rendered config before JSON/TOML/YAML serialization.

`static_config_only` is a `serving.lora_capability` enum value: LoRAs are baked into launch args / static config rather than hot-loaded via API (e.g., `strata:baseline`). It is not a general launch-spec marker.

Exact top-level context roots allowed by `validate_manifest_expressions` and populated by `DeclarativeEngineAdapter` in `src/chassis/engines/declarative.py`:

| Context Root | Type / Contents |
| --- | --- |
| `config` | Serialized `RunConfig` dict (`config.config_id`, `config.runtime`, `config.placement`, etc.) |
| `artifact` | Resolved `ModelArtifact` metadata dict (`artifact.path`, `artifact.format`, `artifact.quant`, etc.) |
| `placement` | Resolved placement dict (`gpu_count`, `safe_gpu_mem_util`, bindings, etc.) |
| `sampler` | Sampler settings dict plus `sampler.non_null` (only explicitly set keys) |
| `overrides` | Copy of `config.runtime.engine_config_overrides` |
| `kv` | Normalized KV cache dict (`kv.k`, `kv.v`) |
| `offload` | `config.placement.offload_strategy` string |
| `reasoning` | Lowercased, stripped `config.reasoning_mode` string |
| `port` | Assigned loopback TCP port (`int`) |
| `hw` | Serialized `HardwareProfile` dict |
| `config_file` | `{"path": "<resolved_abs_path>", "filename": "<rel_filename>"}` when `launch.config_file` is set, else `None` |
| `loras` | List of resolved LoRA dicts (`lora_id`, `path`, `scale`, etc.) |
| `lora` | First entry of `loras` (or `None` when empty); also used per-item in `spread_items` |
| `template` | `{"path": "<resolved_abs_path>"}` when a chat template is attached, else `None` |
| `mmproj` | Resolved multimodal projector path (or `None`) |
| `drafter` | Resolved speculative drafter path (or `None`) |
| `gpu_ordinals_csv` | Comma-separated integer GPU ordinals string |
| `null` | Explicit `None` value |

The static expression validator also permits Jinja literals `true`, `false`, `none`, and the tuning-knob placeholder `value` (used in `tuning_knobs[].flag`).

---

## 5. Validate & Inspect Merged Output

Validate schema, `extends:` resolution, cycle detection, and static expression ASTs:

```bash
./chassis engine validate $CHASSIS_HOME/config/engines.d/llama.cpp/ik_llama.yaml  # default: ~/.local/share/chassis/config/engines.d/llama.cpp/ik_llama.yaml
```

Inspect the resolved merged manifest and contributing source files in load order:

```bash
./chassis engine show llama.cpp:ik_llama --resolved --sources
./chassis engine show llama.cpp:ik_llama --resolved --sources --json
```

---

## 6. Provision, Doctor & Canary

Provision from manifest strategies (`github_release`, `git_script`, `uv_venv`, `git_cmake`, `git_go`, `git_auto_native`) or register an existing local binary:

```bash
./chassis engine install llama.cpp:ik_llama
./chassis engine install llama.cpp:ik_llama --existing-binary /path/to/llama-server
```

Run diagnostics (`adapter.doctor()`) against the active binary:

```bash
./chassis engine doctor llama.cpp:ik_llama
```

Boot an ephemeral `./chassis _worker` canary (respects `serving.startup_timeout_s`, SSE streaming, and the 1s sanity gate):

```bash
./chassis engine canary llama.cpp:ik_llama --artifact <artifact_id>
```

If the manifest declares `provisioning.repo` and a `github_release` strategy, verify live asset-pattern matching, checksum discovery, and `--help` flag compatibility against GitHub Releases (see [UPDATE_GUIDE.md](UPDATE_GUIDE.md)):

```bash
.venv/bin/python scripts/check_upstreams.py --component <engine_id> --probe-binaries --strict
```

---

## 7. Empirical Tuning (`tuning_knobs`)

Declare sweepable parameters in `tuning_knobs`:

```yaml
tuning_knobs:
  - name: "ubatch_size"
    tier: "reasonable"
    flag: ["-ub", "{{value}}"]
    values: [512, 1024, 2048]
    default: 512
  - name: "kv_resident"
    tier: "reasonable"
    override_key: "kv_resident"
    values: [true, false]
    default: true
```

Run a profile-tiered sweep against a config:

```bash
./chassis bench run --config <config_id> --sweep
```

Quick checks target `tier: "quick"` knobs; broader profiles explore `reasonable` / `exhaustive` tiers, record metrics in SQLite, and write calibrated memory budgets back to `configs.d/<config_id>.yaml`.
