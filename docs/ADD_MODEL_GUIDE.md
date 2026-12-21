# Chassis Add-Model & Onboarding Playbook (`ADD_MODEL_GUIDE.md`)

This guide is structured for both **human users** and **coding agents** adding a new local LLM model to Chassis—from weight acquisition or zero-copy registration through `ModelFamily` grouping, add-on attachment, Launch Config (`Slot`) creation, Role pinning, and empirical calibration.

---

## Core Invariants (Never Violate)

1. **Zero-Copy External Model Roots:** Never move, copy, or rename weight files inside user-registered external model directories. `ModelFamily` grouping lives purely as lightweight metadata in `$CHASSIS_HOME/config/model_families.json` (`family_id → [artifact_ids]`).
2. **No `VirtualAlias` Complexity in Setup:** Keep the serving hierarchy strictly 3-tier: **`Role → Launch Config (Slot) → Model Variant`**. Reasoning mode, sampler defaults, and LoRAs live directly on the Launch Config.
3. **Mediated Egress Only:** All Hugging Face searches and weight/template downloads route through `EgressWatchdog` (using optional `HF_TOKEN` from `chmod 0600` `config/secrets.env`) and verify SHA-256 checksums.
4. **Never Serve Uncalibrated Blindly:** New Launch Configs default to `status: uncalibrated` (which compiles a conservative capacity lock in `llama-swap.yaml`). Always run a `quick` calibration + 1-second output-sanity gate before promoting a slot to an API Role.

---

## Step-by-Step Procedure (Human or Coding Agent)

### 1. Acquire or Register Model Weights

Choose either **Hugging Face download** (Xet-accelerated via `EgressWatchdog`) or **zero-copy local registration**:

* **Option A — Hugging Face Download:**
  1. Search repositories via UI (**Models → `+ Add / Download`**) or `GET /api/v1/hf/search?q=<query>`.
  2. Inspect files via `GET /api/v1/hf/repos/<owner>/<repo>/files` and pick the target quant/format (`.gguf`, `.basalt`, `.ninfer`, EXL3 directory, or Strata pack).
  3. Trigger download via `POST /api/v1/downloads/hf` (writes into `$CHASSIS_HOME/data/models/` and verifies SHA-256).
* **Option B — Zero-Copy External Folder:**
  1. Register the directory as a read-only root (`POST /api/v1/artifacts/roots`), then rescan (`POST /api/v1/artifacts/scan`).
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
   * Verify engine LoRA capability matches (`llama.cpp`: supported; `ExLlamaV3`/`Strata`: static slot; `Basalt`/`NInfer`: `none`).
3. **Companion Files:**
   * Link optional vision `mmproj` files or speculative decoding drafters (`DFlash 2`, `MTP`, `DSpark`) directly to the matching variant.

### 4. Select a Hardware-Matched Engine

Inspect compatible engines via `GET /api/v1/updates` (or the **Engines** tab):

* **Blackwell (`sm_120` / `sm_120a`):** Prefer `strata:basalt` (`.basalt` NVFP4) or `ninfer:official` (`.ninfer` v3), plus universal `llama.cpp:baseline`.
* **Ampere (`sm_86`):** Prefer `llama.cpp:llamAmpere` for GGUF (card presets, `--moe-ram-mib`, DFlash 2/MTP) or `exllamav3:tabbyapi` for EXL3.
* **All CUDA GPUs:** `llama.cpp:baseline`, `strata:baseline`, `exllamav3:tabbyapi`.
* Confirm the selected engine passes its native `doctor` check (e.g., `basalt doctor` CUDA 13 `cuBLAS` check) before creating a Launch Config.

### 5. Create the Launch Config (`Slot`) & Assign Role

1. Run the Memory Budget Simulator (`POST /api/v1/memory/simulate`) with your target `n_ctx`, `parallel`, `kv_quant`, `offload_strategy`, and GPU pool(s) to confirm fit within usable VRAM + host RAM.
2. Create the Launch Config (`POST /api/v1/slots` or **Models → `+ Create Config`**):
   * Set **Context (`n_ctx`)**, **Reasoning** (`off` / `low` / `medium` / `high`), **Sampler** defaults, `strip_params`, `template`, and any `loras`.
   * Assign a **Role** category (e.g., `coding`, `creative`, `planning`, `fast`, or a non-API organization group like `experimental`).
   * Star the config if it should appear in **Starred Launches** on Launchpad.
3. Validate and apply to `llama-swap` (`POST /api/v1/router/apply`). Verify zero validation errors from `llama-swap -config llama-swap.pending.yaml -validate`.

### 6. Calibrate Memory & Run Output-Sanity Gate

Run a pause-isolated `quick` benchmark on the new Launch Config:

```bash
chassis bench run --slot <slot_id> --profile quick
```

Verify in the run summary (`GET /api/v1/benchmarks/runs/<run_id>`):
* **`sanity_passed == true`** — structured JSON, short factual QA, and n-gram repetition-loop checks all passed.
* **`observed_peak_mib` & `calibrated_capacities_mib`** written back to `config/slots.d/<slot_id>.yaml` and `status` transitioned to `ready`.
* Check for any `tight_headroom_warning` (<512 MiB remaining) or WDDM/RSS KV-spillover flags; lower `n_ctx` or adjust `kv_quant` if triggered.

### 7. Pin to Active API Role (Optional)

If this Launch Config should serve external API clients under a stable model-agnostic Role name (e.g., `model: "coding"`):

1. Ensure the target Role has **Expose as API Role** enabled in `config/roles.yaml` (and does not collide with an existing `slot_id`).
2. Pin `<role_id> → <slot_id>` in the desired Rig Operating Mode (`PUT /api/v1/roles`) and activate live via `POST /api/v1/modes/<mode_id>/activate`.
3. Confirm with a quick smoke request against `:8080/v1/chat/completions` (or the Inspector's **Quick Test** tab).
