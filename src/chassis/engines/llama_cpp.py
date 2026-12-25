"""Tier-1 llama.cpp engine family adapters (baseline, llamAmpere, custom)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from chassis.core.models import HardwareProfile, ModelArtifact, SlotConfig
from chassis.engines.base import DoctorCheck, DoctorResult, EngineTimings, LaunchSpec
from chassis.library.artifacts import find_gguf_shards

_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z0-9])(?=\s|,|$|=)")

# Sub-4-bit or aggressive custom KV cache types surfaced in quality_shortcuts metadata
_AGGRESSIVE_KV_TYPES = {"q4_0", "q4_1", "iq4_nl", "turbo2", "turbo3", "tq2", "tq3", "sjkvarn2"}


class LlamaCppAdapter:
    """Universal Tier-1 reference adapter for ggml-org/llama.cpp (`llama-server`)."""

    family: str = "llama.cpp"
    variant: str = "baseline"
    supported_formats: tuple[Literal["gguf", "basalt", "ninfer", "strata", "exl3", "safetensors"], ...] = (
        "gguf",
    )
    protocols: tuple[Literal["openai", "anthropic"], ...] = ("openai", "anthropic")
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"] = (
        "per_request"
    )
    requires_integer_cuda_mask: bool = False
    check_endpoint: str = "/health"

    @property
    def component_id(self) -> str:
        return f"{self.family}:{self.variant}"

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        return True

    def upstream_model_name(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None:
        return None

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = list(slot.runtime.quality_shortcuts)
        kv_k = slot.runtime.kv_quant.k.lower()
        kv_v = slot.runtime.kv_quant.v.lower()
        if kv_k in _AGGRESSIVE_KV_TYPES or kv_v in _AGGRESSIVE_KV_TYPES:
            tag = f"kv_quant:{kv_k}/{kv_v}"
            if tag not in shortcuts:
                shortcuts.append(tag)
        return shortcuts

    def _effective_mmproj_path(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None:
        if not slot.runtime.enable_vision:
            return None
        return slot.runtime.mmproj_path or artifact.mmproj_path

    def _collect_ro_binds(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        binary_path: Path,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> list[str]:
        binds: list[str] = [str(binary_path.parent.resolve())]
        model_path = Path(artifact.path).resolve()
        for shard in find_gguf_shards(model_path):
            binds.append(str(shard.resolve()))
        mmproj = self._effective_mmproj_path(slot, artifact)
        if mmproj:
            binds.append(str(Path(mmproj).resolve()))
        if artifact.drafter_path:
            binds.append(str(Path(artifact.drafter_path).resolve()))
        if template_path is not None:
            binds.append(str(template_path.resolve()))
        for lora_id in sorted(lora_paths):
            binds.append(str(lora_paths[lora_id].resolve()))
        return list(dict.fromkeys(binds))

    def _append_sampler_and_reasoning_args(self, argv: list[str], slot: SlotConfig) -> None:
        existing_flags = set(slot.runtime.extra_args)
        sampler = slot.sampler
        flag_pairs: tuple[tuple[str, Any], ...] = (
            ("--temp", sampler.temperature),
            ("--top-p", sampler.top_p),
            ("--top-k", sampler.top_k),
            ("--min-p", sampler.min_p),
            ("--repeat-penalty", sampler.repeat_penalty),
            ("--presence-penalty", sampler.presence_penalty),
            ("--frequency-penalty", sampler.frequency_penalty),
            ("--seed", sampler.seed),
        )
        for flag, value in flag_pairs:
            if value is not None and flag not in existing_flags:
                argv.extend([flag, str(value)])

        reasoning = (slot.reasoning_mode or "").strip().lower()
        has_reasoning_override = bool(
            existing_flags & {"--reasoning", "--reasoning-budget", "--reasoning-effort", "--reasoning-format"}
        )
        if not has_reasoning_override:
            if reasoning == "off":
                argv.extend(["--reasoning-budget", "0"])
            elif reasoning in {"low", "medium", "high"}:
                argv.extend(["--reasoning", "on", "--reasoning-effort", reasoning])

    def _append_variant_args(
        self,
        argv: list[str],
        env_overrides: dict[str, str],
        slot: SlotConfig,
        artifact: ModelArtifact,
        hw: HardwareProfile,
    ) -> None:
        overrides = slot.runtime.engine_config_overrides
        if slot.placement.offload_strategy == "moe_ram_offload":
            if "n_cpu_moe" in overrides and "--n-cpu-moe" not in slot.runtime.extra_args:
                argv.extend(["--n-cpu-moe", str(overrides["n_cpu_moe"])])
            if "override_tensor" in overrides:
                ot_val = overrides["override_tensor"]
                if isinstance(ot_val, list):
                    for item in ot_val:
                        argv.extend(["-ot", str(item)])
                else:
                    argv.extend(["-ot", str(ot_val)])

        # Safe P2P auto-gating for multi-GPU slots when host BAR1 P2P is unavailable
        if len(slot.placement.gpus) > 1 and not hw.p2p_ready:
            env_overrides.setdefault("NCCL_P2P_DISABLE", "1")
            env_overrides.setdefault("GGML_CUDA_DISABLE_P2P", "1")

    def build_launch_spec(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        binary_path: Path,
        port: int,
        hw: HardwareProfile,
        synth_dir: Path,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> LaunchSpec:
        argv: list[str] = [
            str(binary_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            str(Path(artifact.path).resolve()),
            "-c",
            str(slot.runtime.n_ctx),
            "--parallel",
            str(slot.runtime.parallel),
            "-ctk",
            slot.runtime.kv_quant.k,
            "-ctv",
            slot.runtime.kv_quant.v,
            "--jinja",
        ]

        if template_path is not None:
            argv.extend(["--chat-template-file", str(template_path.resolve())])

        mmproj = self._effective_mmproj_path(slot, artifact)
        if mmproj:
            argv.extend(["--mmproj", str(Path(mmproj).resolve())])

        if lora_paths:
            argv.append("--lora-init-without-apply")
            for lora_idx in sorted(lora_paths):
                argv.extend(["--lora", str(lora_paths[lora_idx].resolve())])

        self._append_sampler_and_reasoning_args(argv, slot)

        env_overrides: dict[str, str] = {}
        self._append_variant_args(argv, env_overrides, slot, artifact, hw)

        if slot.runtime.extra_args:
            argv.extend(slot.runtime.extra_args)

        ro_binds = self._collect_ro_binds(slot, artifact, binary_path, template_path, lora_paths)
        return LaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            synthesized_files={},
            ro_bind_paths=ro_binds,
        )

    def list_supported_flags(self, binary_path: Path) -> set[str]:
        if not binary_path.exists():
            return set()
        try:
            proc = subprocess.run(
                [str(binary_path), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            combined = f"{proc.stdout}\n{proc.stderr}"
            return set(_FLAG_RE.findall(combined))
        except Exception:
            return set()

    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult:
        checks: list[DoctorCheck] = []
        exists = binary_path.is_file()
        executable = exists and os.access(binary_path, os.X_OK)
        checks.append(
            DoctorCheck(
                name="binary_executable",
                passed=executable,
                message=(
                    f"Binary found and executable at {binary_path}"
                    if executable
                    else f"Binary missing or not executable: {binary_path}"
                ),
                remediation=None if executable else "Reinstall or chmod +x the llama-server binary.",
            )
        )

        hw_ok = self.matches_hardware(hw)
        checks.append(
            DoctorCheck(
                name="hardware_match",
                passed=hw_ok,
                message=(
                    f"Hardware compatible with {self.component_id}"
                    if hw_ok
                    else f"No GPU matches {self.component_id} hardware predicate"
                ),
                remediation=(
                    None
                    if hw_ok
                    else "Select llama.cpp:baseline or an engine variant matching your GPU SM arch."
                ),
            )
        )

        if executable:
            flags = self.list_supported_flags(binary_path)
            has_core = "--port" in flags and ("--ctx-size" in flags or "-c" in flags)
            checks.append(
                DoctorCheck(
                    name="cli_help_probe",
                    passed=has_core or bool(flags),
                    message=(
                        f"Discovered {len(flags)} CLI flags from --help"
                        if flags
                        else "Binary --help produced no recognizable flags"
                    ),
                    remediation=None if flags else "Verify shared CUDA libraries (ldd) are available.",
                )
            )

        healthy = all(c.passed for c in checks)
        return DoctorResult(
            healthy=healthy,
            summary=f"{self.component_id} doctor {'passed' if healthy else 'failed'}",
            checks=checks,
        )

    def extract_engine_timings(self, payload: dict[str, Any]) -> EngineTimings | None:
        timings = payload.get("timings")
        if not isinstance(timings, dict):
            return None
        prefill_tps = timings.get("prompt_per_second")
        decode_tps = timings.get("predicted_per_second")
        prompt_ms = timings.get("prompt_ms")
        if prefill_tps is None and decode_tps is None and prompt_ms is None:
            return None
        return EngineTimings(
            prefill_tps=float(prefill_tps) if prefill_tps is not None else None,
            decode_tps=float(decode_tps) if decode_tps is not None else None,
            prompt_eval_ms=float(prompt_ms) if prompt_ms is not None else None,
        )


class LlamAmpereAdapter(LlamaCppAdapter):
    """Ampere-optimized fork (JakeATX/llamAmpere) for NVIDIA sm_86 GPUs."""

    variant: str = "llamAmpere"

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        return any(g.sm_major == 8 and g.sm_minor == 6 for g in hw.gpus)

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = super().active_quality_shortcuts(slot)
        overrides = slot.runtime.engine_config_overrides
        extra = set(slot.runtime.extra_args)
        if (
            (overrides.get("moe_cache_prior") is not None and float(overrides["moe_cache_prior"]) > 0)
            or "--moe-cache-prior" in extra
        ) and "moe_cache_prior" not in shortcuts:
            shortcuts.append("moe_cache_prior")
        return shortcuts

    def _append_variant_args(
        self,
        argv: list[str],
        env_overrides: dict[str, str],
        slot: SlotConfig,
        artifact: ModelArtifact,
        hw: HardwareProfile,
    ) -> None:
        super()._append_variant_args(argv, env_overrides, slot, artifact, hw)
        overrides = slot.runtime.engine_config_overrides
        extra = set(slot.runtime.extra_args)

        # Card preset (e.g. ["24dense", "headless"] or "24dense")
        if "preset" in overrides and "--preset" not in extra:
            preset = overrides["preset"]
            argv.append("--preset")
            if isinstance(preset, list):
                argv.extend(str(p) for p in preset)
            else:
                argv.append(str(preset))

        # Bounded hot-expert RAM tier for MoE models
        if "moe_ram_mib" in overrides and "--moe-ram-mib" not in extra:
            argv.extend(["--moe-ram-mib", str(int(overrides["moe_ram_mib"]))])

        # SJ-KVaRN KV cache body layout
        kv_names = (slot.runtime.kv_quant.k.lower(), slot.runtime.kv_quant.v.lower())
        if "sjkvarn_body_type" in overrides and "--sjkvarn-body-type" not in extra:
            argv.extend(["--sjkvarn-body-type", str(overrides["sjkvarn_body_type"])])
        elif any(k.startswith("sjkvarn") for k in kv_names) and "--sjkvarn-body-type" not in extra:
            argv.extend(["--sjkvarn-body-type", "auto"])

        # DFlash 2 / DSpark / MTP speculative decoding (llamAmpere v0.9.2+)
        if artifact.drafter_path and "-md" not in extra and "--model-draft" not in extra:
            argv.extend(["-md", str(Path(artifact.drafter_path).resolve())])
        if "spec_type" in overrides and "--spec-type" not in extra:
            argv.extend(["--spec-type", str(overrides["spec_type"])])
        if "spec_draft_n_min_adaptive" in overrides and "--spec-draft-n-min-adaptive" not in extra:
            argv.extend(["--spec-draft-n-min-adaptive", str(int(overrides["spec_draft_n_min_adaptive"]))])
        if "spec_draft_n_max" in overrides and "--spec-draft-n-max" not in extra:
            argv.extend(["--spec-draft-n-max", str(int(overrides["spec_draft_n_max"]))])
        if "spec_draft_window" in overrides and "--spec-draft-window" not in extra:
            argv.extend(["--spec-draft-window", str(int(overrides["spec_draft_window"]))])
        if "spec_draft_p_min" in overrides and "--spec-draft-p-min" not in extra:
            argv.extend(["--spec-draft-p-min", str(overrides["spec_draft_p_min"])])
        if "spec_draft_vocab_map" in overrides and "--spec-draft-vocab-map" not in extra:
            argv.extend(["--spec-draft-vocab-map", str(overrides["spec_draft_vocab_map"])])

        # Opt-in Agent Failure-Loop Guard (llamAmpere v0.9.2+)
        if "agent_loop_warn" in overrides and "--agent-loop-warn" not in extra:
            argv.extend(["--agent-loop-warn", str(int(overrides["agent_loop_warn"]))])
        if "agent_loop_block" in overrides and "--agent-loop-block" not in extra:
            argv.extend(["--agent-loop-block", str(int(overrides["agent_loop_block"]))])

        # llamAmpere v0.9.3: DFlash-2 proposal temperature scaling
        if (
            "draft_temp_scale" in overrides
            and "--draft-temp-scale" not in extra
            and "--spec-draft-temp-scale" not in extra
        ):
            argv.extend(["--draft-temp-scale", str(overrides["draft_temp_scale"])])

        # llamAmpere v0.9.3: token embedding placement (host RAM by default; --embd-gpu keeps on GPU)
        if overrides.get("embd_gpu") is True and "--embd-gpu" not in extra and "--embd-host" not in extra:
            argv.append("--embd-gpu")
        elif overrides.get("embd_gpu") is False and "--embd-host" not in extra and "--embd-gpu" not in extra:
            argv.append("--embd-host")

        # llamAmpere v0.9.2.1+ / v0.9.3: decode-only MoE Cache-Prior bias & dynamic coding protection
        if "moe_cache_prior" in overrides and "--moe-cache-prior" not in extra:
            argv.extend(["--moe-cache-prior", str(overrides["moe_cache_prior"])])
        if overrides.get("moe_cache_prior_code_dyn") is True and "--moe-cache-prior-code-dyn" not in extra:
            argv.append("--moe-cache-prior-code-dyn")
        elif overrides.get("moe_cache_prior_code_dyn") is False and "--no-moe-cache-prior-code-dyn" not in extra:
            argv.append("--no-moe-cache-prior-code-dyn")
        if "moe_cache_prior_code_prot_low" in overrides and "--moe-cache-prior-code-prot-low" not in extra:
            argv.extend(["--moe-cache-prior-code-prot-low", str(int(overrides["moe_cache_prior_code_prot_low"]))])
        if "moe_cache_prior_code_prot_high" in overrides and "--moe-cache-prior-code-prot-high" not in extra:
            argv.extend(["--moe-cache-prior-code-prot-high", str(int(overrides["moe_cache_prior_code_prot_high"]))])
        if "moe_cache_prior_code_scale" in overrides and "--moe-cache-prior-code-scale" not in extra:
            argv.extend(["--moe-cache-prior-code-scale", str(overrides["moe_cache_prior_code_scale"])])
        if "moe_cache_prior_layer_scale" in overrides and "--moe-cache-prior-layer-scale" not in extra:
            argv.extend(["--moe-cache-prior-layer-scale", str(overrides["moe_cache_prior_layer_scale"])])
        if "moe_cache_prior_margin_tau" in overrides and "--moe-cache-prior-margin-tau" not in extra:
            argv.extend(["--moe-cache-prior-margin-tau", str(overrides["moe_cache_prior_margin_tau"])])

        # llamAmpere v0.9.3: opt-in SJ-KVaRN 4/4 KV cache (e.g. Muse Glimmer 1.5)
        if overrides.get("ink_kv44") is True:
            env_overrides.setdefault("LLAMA_INK_KV44", "1")
        elif overrides.get("ink_kv44") is False:
            env_overrides.setdefault("LLAMA_INK_KV44", "0")

        # Optional bit-packed attention mask for tight 8-12GB VRAM cards
        if overrides.get("kq_mask_packed"):
            env_overrides.setdefault("LLAMA_KQ_MASK_PACKED", "1")

        # P2P auto-gating: enforce safe layer split if P2P is unavailable on multi-GPU
        if (
            len(slot.placement.gpus) > 1
            and not hw.p2p_ready
            and "--split-mode" not in extra
            and "-sm" not in extra
        ):
            argv.extend(["--split-mode", "layer"])


class LlamaCppCustomAdapter(LlamaCppAdapter):
    """User-defined llama.cpp drop-in variant (e.g., ik_llama.cpp or local custom builds)."""

    variant: str = "custom"
