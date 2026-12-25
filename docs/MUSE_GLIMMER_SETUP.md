# Muse Glimmer 1.5 30B — Dual-GPU Setup, Benchmarks & P2P Guide

**Date:** 2026-12-25  
**Reference Tier:** 2× 24 GB Ampere GPUs (`sm_86`, ~46.8 GiB combined usable VRAM, PCIe 3.0 ×8 `PHB`, ReBAR ON, 225 W power cap per card) · Linux with NVIDIA Open Kernel Module (BAR1 P2P enabled)  
**Serving Stack:** Chassis · `llama.cpp:llamAmpere` `v0.9.3.1` · `llama-swap` `v286`

---

## 1. Installed Models, Companions & LoRAs (~49 GiB Total)

Base weights + companions live in `~/.chassis/data/models/muse-glimmer-1.5-30b/` (auto-discovered by Chassis):

| Purpose | Repo | File | Size | Chassis ID |
| :--- | :--- | :--- | ---: | :--- |
| **Base — Fast (Single GPU 1)** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 14.61 GiB | `sha256:23f88bb5cd867754` |
| **Base — HQ (Dual 24 GB GPU)** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-Q8_0.gguf` | 27.58 GiB | `sha256:e2b31858b882f257` |
| **Speculative Drafter** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1.75 GiB | Auto-attached (`-md`) |
| **Vision Projector** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | 3.59 GiB | Auto-attached (`--mmproj`) |

Registered GGUF LoRA adapters live in `~/.chassis/data/loras/` (`base_arch: muse-glimmer`):

| LoRA ID | Repo | File | Size | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `spellbreak-uncensored` | `spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF` | `Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf` | 113 MiB | Native attention-only LoRA (`alpha: 32`); exact match to merged release |
| `amuse-glummer-v1` | `fosslora/Amuse-Glummer-30B-v1-LoRA` | `Amuse-Glummer-30B-v1-LoRA-F16.gguf` | 732 MiB | Rank-64 (`alpha: 64`) extraction of `TheDrummer/Amuse-Glummer-30B-v1` (99.87% weights / 99.86% top-1 match); use `reasoning_effort: medium` |

---

## 2. Active Chassis Configuration

Both slots preload both LoRAs via `--lora-init-without-apply` and bind them via `llama-swap` `filters.setParamsByID` (`~/.chassis/config/llama-swap.yaml` & `~/.chassis/config/roles.yaml`), enabling **0-second switching** between `coder` (Spellbreak always on) and `creative` (Amuse-Glummer always on) with no VRAM reload.

### Slot Summary

| Slot | Model & Quant | GPUs & Split | Context & KV | Overrides / Flags | Vision (`mmproj`) | Calibrated VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`glimmer-fast`** | `UD-Q4_K_XL` (14.6 GiB) | **GPU 1 only** (headless) | **512K** (`524288`) · `sjkvarn4` / `sjkvarn4` | `spec_type: draft-dflash`, `sjkvarn_body_type: auto`, `ink_kv44: true` (`LLAMA_INK_KV44=1`), `embd_gpu: true`, `-fa on -ngl 999` | **OFF** *(toggleable; add `--no-mmproj-offload` for host RAM)* | `gpu1: 21,504 MiB` (observed 21,033) |
| **`glimmer-hq`** | `Q8_0` (27.6 GiB) | **GPU 0 + GPU 1** · `--split-mode layer` | **512K** (`524288`) · `q8_0` / `q8_0` | `spec_type: draft-dflash`, `embd_gpu: true`, `-fa on -ngl 999 --split-mode layer` | **ON** (`mmproj-BF16`, toggleable in UI) | `gpu0: 18,432 MiB` / `gpu1: 21,504 MiB` (observed 17,133 / 20,463) |

### Alias & Role Mapping (`roles.yaml`)

| API Model / Role | Target Slot | Active LoRA (`setParamsByID`) | Reasoning Effort |
| :--- | :--- | :--- | :--- |
| **`coder`** *(roles: `coding`, `chatting`, `research`)* | `glimmer-hq` | `spellbreak-uncensored` (`id: 0, scale: 1.0`) — **always on** | `high` |
| **`creative`** *(role → alias `amuse`)* | `glimmer-hq` | `amuse-glummer-v1` (`id: 1, scale: 1.0`) — **always on** | `medium` |
| **`coder-fast`** *(role: `fast`)* | `glimmer-fast` | `spellbreak-uncensored` (`id: 0, scale: 1.0`) — **always on** | `medium` |
| **`amuse-fast`** | `glimmer-fast` | `amuse-glummer-v1` (`id: 1, scale: 1.0`) — **always on** | `medium` |

---

## 3. Empirical Benchmark Results (225 W Power Cap)

Measured with `llamAmpere v0.9.3.1`, ~1.5K token coding prompt (`coder`) and creative prompt (`amuse`), 256 output tokens, `temperature: 0.2`.

### A. `glimmer-fast` — Single Headless 24 GB Ampere GPU (GPU 1, `UD-Q4_K_XL` + Both LoRAs)

| Configuration | Context & KV | `coder-fast` TG | `amuse-fast` TG | Prefill (`coder-fast`) | DFlash Acceptance (`coder-fast`) | GPU 1 VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| DFlash-2 **OFF** | 256K `q8_0` | 27.1 t/s | 25.0 t/s | 924 t/s | — | 17,737 MiB |
| Baseline (DFlash-2 ON) | 256K `q8_0` | 60.7 t/s *(2.24×)* | 48.7 t/s *(1.95×)* | **1,058 t/s** | 26.0% (mean 2.85) | 20,721 MiB |
| `GGML_CUDA_DENSE_TC=1` + `--embd-gpu` | 256K `q8_0` | 62.6 t/s | 47.9 t/s | 715 t/s *(slower)* | 27.2% (mean 2.97) | 20,721 MiB |
| **`sjkvarn4` + `LLAMA_INK_KV44=1` + `--embd-gpu`** *(Active)* | **512K** (13 global 4-bit + 39 SWA F16) | **79.6 t/s** *(+31%)* | **51.7 t/s** *(+6%)* | 595 t/s | **39.8%** (mean 3.79) | **21,033 MiB** |
| Base without `--lora` flags (reference) | 256K `q8_0` | 77.2 t/s *(base)* | — | 556 t/s | 36.6% (mean 3.54) | 19,875 MiB |

### B. `glimmer-hq` — Dual 24 GB Ampere GPUs (`Q8_0` + `mmproj-BF16` + DFlash-2)

| Configuration | Context & KV | `coder` TG | `amuse` TG | Prefill (`coder`) | DFlash Acceptance (`coder`) | VRAM (GPU 0 / GPU 1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`--split-mode layer`, 512K `q8_0`** *(Active)* | **512K `q8_0`** (KLD `0.0012`) | **56.6 t/s** | 32.2 t/s | **939 t/s** | 44.5% (mean 4.18) | **17,133 / 20,463 MiB** |
| `--split-mode layer`, 1M `q8_0` + `DENSE_TC=1` | 1M `q8_0` | 47.4 t/s | 31.8 t/s | 894 t/s | 37.1% (mean 3.68) | 19,688 / 23,389 MiB *(tight)* |
| `--split-mode layer`, 1M `sjkvarn4` + `LLAMA_INK_KV44=1` | **1M** (13 global 4-bit + 39 SWA F16) | 47.5 t/s | **34.8 t/s** | 534 t/s | 35.5% (mean 3.54) | **17,232 / 20,683 MiB** |
| **`--split-mode tensor` + BAR1 P2P** *(base, no `--lora`)* | 512K `q8_0` | **81.0 t/s** *(base)* | — | 626 t/s | **51.8%** (mean 4.72) | 17,399 / 21,185 MiB |

### Key Findings
* **DFlash-2 is essential** (1.95×–2.65× decode speedup even with LoRAs attached).
* **`llamAmpere`’s `sjkvarn4` + `LLAMA_INK_KV44=1`** natively implements the **13 global 4-bit / 39 SWA F16** split (`GGML_SJKVARN_GQA16H=1` single-pass Ampere kernel) — doubling `glimmer-fast` to **512K on a single 24 GB GPU** while jumping decode from **60.7 → 79.6 t/s**.
* **Leave `GGML_CUDA_DENSE_TC` OFF** on GGUF MMQ paths (it reduced prompt prefill from 1,058 → 715 t/s).
* **BAR1 P2P `--split-mode tensor`** reached **81.0 t/s at full `Q8_0`**, but currently crashes when combined with runtime `--lora` (see Section 5).

---

## 4. How to Re-Enable BAR1 P2P After Kernel Updates

If you use a P2P-patched NVIDIA open kernel module (`nv-open-p2p` / `p2p.patch`) outside of DKMS, **Linux kernel updates replace it with the stock NVIDIA module** (which disables `cuDeviceCanAccessPeer`).

Whenever `uname -r` advances to a new kernel, rebuild and install into `updates/nvidia-p2p` and reboot:

```bash
cd <path-to-nv-open-p2p>
make clean
make modules -j$(nproc)
sudo make modules_install INSTALL_MOD_DIR=updates/nvidia-p2p -j$(nproc)
sudo depmod -a
sudo update-initramfs -u -k $(uname -r)
sudo reboot
```

### Verify After Reboot
```bash
# 1. Confirm patched module is loaded (should point to updates/nvidia-p2p/nvidia.ko)
modinfo -n nvidia

# 2. Confirm CUDA peer-to-peer access returns 1 in both directions
python3 -c "
import ctypes
lib = ctypes.CDLL('libcuda.so.1'); lib.cuInit(0)
d0, d1, c01, c10 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
lib.cuDeviceGet(ctypes.byref(d0), 0); lib.cuDeviceGet(ctypes.byref(d1), 1)
lib.cuDeviceCanAccessPeer(ctypes.byref(c01), d0, d1)
lib.cuDeviceCanAccessPeer(ctypes.byref(c10), d1, d0)
print(f'P2P: 0->1={c01.value}, 1->0={c10.value}')
"
```

### Optional Host Tweaks
* **Persistence Mode:** `sudo nvidia-smi -pm 1` (avoids cold-start delays and power-cap resets).
* **Memlock Limit:** Set `memlock unlimited` in `/etc/security/limits.conf` if using `--embd-host` or `--no-mmproj-offload`.
* **Power Profile:** `low` (228 W) is ideal for quiet decode; switch to Chassis `balanced` (280 W) for heavy 128K–1M prompt prefill.

---

## 5. Future Optimizations & Upstream Fixes to Watch

1. **Runtime `--lora` under `--split-mode tensor` (`llama.cpp` / `llamAmpere`):**
   * *Current blocker:* `llama-adapter.cpp` allocates `lora_a` and `lora_b` in the base tensor’s `ggml-backend-meta` buffer without assigning matching split states (`SPLIT_AXIS_1` for `lora_b` on column-parallel weights; `SPLIT_AXIS_0` for `lora_a` on row-parallel weights), causing `ggml-backend-meta.cpp:928` (`GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN)`) to abort on decode.
   * *Payoff once fixed upstream:* Switch `glimmer-hq` from `--split-mode layer` to `--split-mode tensor` + `GGML_CUDA_P2P_CONFIRMED=1` to jump `Q8_0` decode from **~56.6 t/s → ~80+ t/s** while keeping 0-second LoRA hot-swapping.
2. **Pre-Merged `Q8_0` Alternative (if you want 80+ t/s before upstream fixes LoRA tensor-split):**
   * Pull `spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF` (`Q8_0`, 27.58 GiB) and `bartowski/TheDrummer_Amuse-Glummer-30B-v1-GGUF` (`Q8_0`, 27.58 GiB) as standalone `--split-mode tensor` slots with `GGML_CUDA_P2P_CONFIRMED=1`.
3. **Full 1M Context on `glimmer-hq`:**
   * Anytime you need 1,048,576 context on `glimmer-hq`, switch `n_ctx: 1048576`, `kv_quant: {k: sjkvarn4, v: sjkvarn4}`, `ink_kv44: true` — fits in the same ~17.2 / 20.7 GiB VRAM footprint.
4. **Upstream `llama.cpp` PR `#35154` (`--cache-type-k-swa` / `--cache-type-v-swa`):**
   * Adds per-layer-type KV flags to standard `llama.cpp` (already covered in `llamAmpere` via `sjkvarn4` + `LLAMA_INK_KV44=1`).
5. **`strata:basalt-ampere` A/B Testing:**
   * Once `libcublas.so.13` is installed, benchmark `Basalt-Ampere` (`k8v4`/`k8v5` KV + DFlash-2) against `llamAmpere`.
