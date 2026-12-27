# Chassis

**Chassis** is a generalizable, hardware-adaptive local LLM serving and optimization control plane for **Linux + NVIDIA** and **Windows + NVIDIA**, scaling cleanly from a single consumer GPU to multi-GPU and heterogeneous rigs.

## Key Capabilities
- **Hardware-Adaptive Discovery:** Auto-detects 1..N NVIDIA GPUs (`pynvml`), SM architectures, PCIe gen/width, ReBAR, P2P topology, display vs. headless headroom, host RAM, CPU SIMD, and CUDA 12/13 runtime readiness.
- **Hop Semantics:** Unboxed serving is zero-hop (clients talk directly to `llama-swap`); opt-in `bwrap --unshare-net` adds exactly one local loopback↔UDS hop via the host `TcpToUdsBridge`.
- **Zero-Hop Serving & Decoupled Supervision:** Compiles validated `llama-swap` configs (`-validate` gate) with integer MiB capacity pools, `RoleAlias` profiles, and orphan-proof `chassis _worker` process containment (`systemd --user` scope / `setsid` / opt-in `bwrap --unshare-net` on Linux; Win32 Job Objects + named Event `_worker-stop` on Windows) plus an NVML VRAM-release barrier.
- **Declarative Multi-Engine Architecture:** Single-file YAML manifests (`ComponentManifest` / `EngineManifest`) with `extends:` inheritance, sandboxed native expression rendering, per-GPU compatibility matching, and unified provisioning covering core defaults (`llama.cpp:baseline`, `vllm:baseline`, `strata:baseline`), the Ampere reference fork (`llama.cpp:llamAmpere`), specialized variants (`Basalt`, `Basalt-Ampere`, `NInfer`, `ExLlamaV3/TabbyAPI`), and user forks in `$CHASSIS_HOME/config/engines.d/`.
- **Empirical Tuning & Performance Matrix:** Pause-isolated Mode A/B sweeps, analytically seeded max-context/VRAM probes, thinking-model-safe SSE metrics, 1-second output-sanity gate, opt-in clamped Linux power sweeps, and privacy-scrubbed CSV/TSV/JSONL Performance Matrix sharing.
- **Lightweight Web SPA (+ PWA) & Animated TUI Wizard:** React 19 + Tailwind v4 Web UI (`Launchpad`, `Models`, `Engines`, `Benchmarks`, `Rig`, `Settings`, + dynamic plugin rail) and Textual/Rich `chassis init` wizard with headless/plain automation modes.
- **Ecosystem Ready:** Scoped `plugin.json` tab plugins, `router_exclusive` / `ephemeral_worker` evaluation leases, and SHA-256 provenance snapshots for **Chariot**, **Canary**, and **ComfyUI**.

## Documentation
- **[setup.md](setup.md)** — Canonical agent-driven setup playbook (Phases 0–7): read-only `--json` inspection first, engine/slot/role design, security & sandboxing, calibration, and troubleshooting/resume.
- **[docs/SPEC.md](docs/SPEC.md)** — Canonical v1.0 concept & technical specification.
- **[IMPLEMENTATION.md](IMPLEMENTATION.md)** — Repository layout, frozen Phase 0 contracts, milestone breakdown, and CI/security verification gates.
- **[docs/ADD_ENGINE_GUIDE.md](docs/ADD_ENGINE_GUIDE.md)** — Human & coding-agent playbook for authoring, forking (`extends:`), validating, canarying, and tuning declarative engine manifests ([engine_manifest.schema.json](docs/engine_manifest.schema.json)).
- **[docs/ADD_MODEL_GUIDE.md](docs/ADD_MODEL_GUIDE.md)** — Human & coding-agent playbook for onboarding new models, `ModelFamily` companions, and new architectures.
- **[docs/UPDATE_GUIDE.md](docs/UPDATE_GUIDE.md)** — Human & coding-agent playbook for staging, assessing, promoting, and rolling back `llama-swap` and engine releases.
