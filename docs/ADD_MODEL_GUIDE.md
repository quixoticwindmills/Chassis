# Chassis Add-Model & Onboarding Playbook (`ADD_MODEL_GUIDE.md`)

This guide is structured for both **human users** and **coding agents** adding a new local LLM model to Chassis—from weight acquisition or zero-copy registration through `ModelFamily` grouping, add-on attachment, Config (`RunConfig`) creation, Role pinning, and empirical calibration.

---

## Core Invariants (Never Violate)

1. **Zero-Copy External Model Roots:** Never move, copy, or rename weight files inside user-registered external model directories. `ModelFamily` grouping lives purely as lightweight metadata in `$CHASSIS_HOME/config/model_families.json` (`family_id → [artifact_ids]`).
2. **Clean 3-Tier Hierarchy:** **Models → Configs (user-defined `tags`, purely organizational) → API Roles** (pure `role -> config_id` pointers in flat `config/roles.yaml`). Reasoning mode, sampler defaults, and LoRAs live directly on the Config.
3. **Mediated Egress Only:** All Hugging Face searches and weight/template downloads route through `EgressWatchdog` (using optional `HF_TOKEN` from `chmod 0600` `config/secrets.env`) and verify SHA-256 checksums.
4. **Never Serve Uncalibrated Blindly:** New Configs default to `status: uncalibrated` (which compiles a conservative capacity lock in `llama-swap.yaml`). Always run a `quick` calibration + 1-second output-sanity gate before pinning a Config to an API Role.

---

## Step-by-Step Procedure (Human or Coding Agent)

### 1. Acquire or Register Model Weights

Choose either **Hugging Face download** (async, resumable via `EgressWatchdog`) or **zero-copy local registration**:

* **Option A — Hugging Face Download:**
  1. Search repositories via UI (**Models → `+ Add / Download`**) or `GET /api/v1/hf/search?q=<query>`.
  2. Inspect files via `GET /api/v1/hf/repos/<owner>/<repo>/files` (recursively lists repo files) and pick the target quant/format (`.gguf`, `safetensors` snapshot, `.basalt`, `.ninfer`, EXL3 directory, or Strata pack).
  3. Trigger async download via `POST /api/v1/downloads/hf` (`202 Accepted` with `job_id`; monitor/cancel via `GET`/`DELETE /api/v1/downloads/{job_id}`). New managed downloads write into `$CHASSIS_HOME/data/models/<family>/<format>/<variant>/` with HTTP `Range` resume, automatic multi-shard GGUF expansion, and SHA-256 verification.
* **Option B — Zero-Copy External Folder:**
  1. Register the directory as a read-only root (`POST /api/v1/artifacts/roots`), then rescan (`POST /api/v1/artifacts/scan`, optionally `?compute_sha256=true` to compute full file SHA-256 digests).
  2. Verify the new `ModelArtifact` appears in `GET /api/v1/artifacts` with parsed header metadata (`format`, `arch`, `n_layer`, `n_head_kv`, `head_dim`, `quant`, `size_bytes`, `sha256`).

### 2. Resolve or Assign `ModelFamily` Lineage

1. Check if Chassis auto-inferred the parent `ModelFamily` from Hugging Face `base_model` metadata or GGUF/config headers (e.g., `Qwen3 27B`).
2. If lineage is ambiguous (common for custom merges, community quant repos, or local folders), explicitly assign the artifact to either:
   * An **Existing Model Family** (grouping it alongside sibling quants like `GGUF Q6_K`, `Basalt NVFP4`, `EXL3 4.5bpw` for apples-to-apples Benchmarks & Engine head-to-head stats), or
   * A **New Model Family** in `config/model_families.json`.

### 3. Attach Scoped Files & Add-ons (on the Model Page)

All add-ons remain deduplicated in `data/templates/` and `data/loras/` and are linked on the Model Page:

1. **Chat Template (`.jinja`):**
   * Attach a family-default template (with optional per-quant override) if the model needs community fixes (e.g., thinking/tool-call formatting).
   * Always run dialect validation first:
     ```bash
     chassis template validate path/to/template.jinja
     ```
2. **Compatible LoRAs:**
   * Import via `chassis lora import <path>` (or UI) so GGUF KV / PEFT `adapter_config.json` headers tag `base_arch`, `format`, and `rank`.
   * Verify engine LoRA capability matches (`llama.cpp`: GGUF per-request; `vllm:baseline`: PEFT per-request via `model_name` routing; `ExLlamaV3`/`Strata`: `static_config_only`; `Basalt`/`NInfer`: `none`).
3. **Vision / `mmproj` / Audio / Media & Companion Files:**
   * Sibling `*mmproj*`, `*vision*`, `*audio*`, `*media*`, and `*draft*`/`*dflash*`/`*mtp*` files are auto-discovered across roots (`GET /api/v1/artifacts/media`) and excluded from base LLM listings.
   * Attach shared `mmproj`, vision, audio, media, or drafter files once at the **Model Family** level (or scoped to specific quants) via **Models → Family Page → `+ Attach mmproj / Media`** or `POST /api/v1/families/<family_id>/companions`. Individual Configs can toggle `enable_vision` / `mmproj_path` and opt-in `enable_drafter` / `drafter_path` in **Modify**.

### 4. Select a Hardware-Matched Engine

Inspect compatible engines and per-GPU rankings via `GET /api/v1/engines` + `POST /api/v1/engines/compatibility` (or the **Engines** tab):

* **Core Base Defaults:** `llama.cpp:baseline` (GGUF), `vllm:baseline` (`safetensors` — BF16/FP16/AWQ/GPTQ/FP8/NVFP4), `strata:baseline` (`.strata`/`.gguf`).
* **Ampere (`sm_86` / `sm_80`):** `llama.cpp:llamAmpere` is auto-enabled by default on `sm_86` and outranks generic `llama.cpp:baseline` (`priority: 80`); `strata:basalt-ampere` (`dunkman/Basalt-Ampere`) for `.basalt` packs; `exllamav3:tabbyapi` for EXL3.
* **Blackwell (`sm_120` / `sm_120a`):** `strata:basalt` (`.basalt` NVFP4, requires CUDA 13 cuBLAS) or `ninfer:official` (`.ninfer`), plus `vllm:baseline` (native FP8/NVFP4/MXFP4) and `llama.cpp:baseline`.
* Confirm the selected engine passes its native `doctor` check (`POST /api/v1/engines/<engine_id>/doctor` or `chassis engine doctor <engine_id>`) before creating a Config.

### 5. Create the Config (`RunConfig`) & Assign Tags

1. Run the Memory Budget Simulator (`POST /api/v1/memory/simulate`, passing `engine_component`) with your target `n_ctx`, `parallel`, `kv_quant`, `offload_strategy`, and GPU pool(s) to confirm fit within usable VRAM + host RAM.
2. Create the Config (`POST /api/v1/configs` or `chassis config create <config_id> --artifact ... --tag ...`):
   * Set **Context (`n_ctx`)**, **Reasoning** (`off` / `low` / `medium` / `high`), **Sampler** defaults, `strip_params`, `template`, and any `loras`.
   * Add user-defined **`tags`** (e.g., `coding-candidate`, `dflash`) — organizational only, zero routing side effects.
   * Star the config if it should appear in **Starred Launches** on Launchpad.
3. Validate and apply to `llama-swap` (`POST /api/v1/router/apply`). Verify zero validation errors from `llama-swap -config llama-swap.pending.yaml -validate`.

### 6. Calibrate Memory & Run Output-Sanity Gate

Run a pause-isolated `quick` benchmark on the new Config:

```bash
chassis bench run --config <config_id> --profile quick
```

Verify in the run summary (`GET /api/v1/benchmarks/runs/<run_id>`):
* **`sanity_passed == true`** — structured JSON, short factual QA, and n-gram repetition-loop checks all passed.
* **`observed_peak_mib` & `calibrated_capacities_mib`** written back to `config/configs.d/<config_id>.yaml` and `status` transitioned to `ready`.
* Check for any `tight_headroom_warning` (<512 MiB remaining) or WDDM/RSS KV-spillover flags; lower `n_ctx` or adjust `kv_quant` if triggered.

### 7. Pin to Active API Role (Optional)

If this Config should serve external API clients under a stable model-agnostic API Role name (e.g., `model: "coding"`):

1. Ensure the Role exists in flat `config/roles.yaml` (`chassis role create <role_id>`) and does not collide with an existing `config_id`.
2. Pin `<role_id> -> <config_id>` (`chassis role set <role_id> <config_id>` or `PUT /api/v1/roles/{role_id}`); the router recompiles automatically. Deleting/disabling the Config unpins referencing Roles.
3. Confirm with a quick smoke request against `:8080/v1/chat/completions` (or the Inspector's **Quick Test** tab).

---

## Developer / Coding-Agent Checklist: Adding First-Class Support for a New Model Architecture / Family

When adding code-level support for a brand-new open-weights architecture (e.g., `nemochonk`, `muse-glimmer`), verify all four layers before closing out:

1. **GGUF Architecture & Hybrid-Attention Metadata (`src/chassis/library/artifacts.py`):**
   * Confirm the exact `general.architecture` string from upstream `src/llama-arch.cpp` (e.g., `"nemochonk"`, `"muse-glimmer"`).
   * For **hybrid linear-attention** or **sliding-window attention (SWA)** models with >64 layers, verify `parse_gguf_header()` captures per-layer `attention.head_count_kv` arrays (cap is currently `256`) and emits `attention_layer_count`, `sliding_window`, and `effective_kv_ratio` (e.g., `0.25` for 3:1 SWA) into `artifact.metadata` so both `bench/estimator.py` and the Web UI compute accurate 128K–1M context VRAM estimates automatically.
2. **Quantization & Companion Filename Patterns (`src/chassis/library/artifacts.py`):**
   * Verify any new quant naming conventions (e.g., Unsloth `UD-*`, `*_XL`, `IQ4_NL`, `MXFP4`) and GGML tensor type IDs match `_GGML_TYPE_NAMES`, `_QUANT_FILENAME_RE`, and the shared `infer_family_name()` normalizer in `artifacts.py` so sibling quants auto-group into one `ModelFamily` and per-GPU compatibility rules evaluate accurately.
   * Verify any new multimodal/speculative companion naming (e.g., `*perception*.gguf`, `*dflash*.gguf`, `*mtp*.gguf`) is included in `_find_all_companion_files()` and `_is_companion_gguf_filename()` so companions attach automatically instead of showing up as standalone base models.
3. **Starter Models Catalog Hygiene (`src/chassis/library/starter_models.json`):**
   * Always provide a real `hf_repo` (entries with empty `hf_repo` are hidden from the `chassis init` wizard) and an explicit `estimated_kv_mib` for hybrid/SWA architectures whose KV footprint differs from dense-model heuristics. Engine compatibility is ranked dynamically from engine manifests rather than hardcoded per-fork lists.
4. **Synthetic GGUF Contract Test (`tests/contract/test_adapter_llama_cpp.py`, `tests/unit/test_phase_b_artifacts.py`):**
   * Add a test using `write_synthetic_gguf()` (which supports scalar + `list[int]` GGUF arrays and tensor info entries) verifying `arch`, `quant_scheme`/`quant_meta`, `attention_layer_count`/`sliding_window`/`effective_kv_ratio`, companion discovery, `infer_family_name()`, and `estimate_memory_footprint()`.
