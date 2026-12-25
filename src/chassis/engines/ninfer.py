"""NInfer engine family adapters (official sm_120a/121a Linux + community forks) with TOML synthesis."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from chassis.core.models import HardwareProfile, ModelArtifact, SlotConfig
from chassis.engines.base import DoctorCheck, DoctorResult, EngineTimings, LaunchSpec

_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z0-9])(?=\s|,|$|=)")


def _toml_val(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_toml(sections: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = []
    for section_name, kv in sections.items():
        if not kv:
            continue
        lines.append(f"[{section_name}]")
        for key, val in kv.items():
            if val is not None:
                lines.append(f"{key} = {_toml_val(val)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


class NInferAdapter:
    """Adapter for `ninfer-serve` official Blackwell (`sm_120a`/`sm_121a`) and community forks."""

    family: str = "ninfer"
    variant: str = "official"
    supported_formats: tuple[Literal["gguf", "basalt", "ninfer", "strata", "exl3", "safetensors"], ...] = (
        "ninfer",
    )
    protocols: tuple[Literal["openai", "anthropic"], ...] = ("openai", "anthropic")
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"] = "none"
    requires_integer_cuda_mask: bool = False
    check_endpoint: str = "/health"

    def __init__(self, variant: str = "official") -> None:
        self.variant = variant
        self.supported_formats = ("ninfer", "gguf") if variant != "official" else ("ninfer",)

    @property
    def component_id(self) -> str:
        return f"{self.family}:{self.variant}"

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        if self.variant == "official":
            is_linux = hw.os_name.lower() == "linux"
            has_blackwell = any((g.sm_major, g.sm_minor) in {(12, 0), (12, 1)} for g in hw.gpus)
            return is_linux and has_blackwell
        # Community forks support Linux & Windows on Ampere/Ada/Blackwell
        return any((g.sm_major, g.sm_minor) >= (8, 0) for g in hw.gpus)

    def upstream_model_name(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None:
        return None

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = list(slot.runtime.quality_shortcuts)
        kv = slot.runtime.kv_quant.k.lower()
        if kv in {"nvfp4", "fp8", "int8"} and f"kv_dtype:{kv}" not in shortcuts:
            shortcuts.append(f"kv_dtype:{kv}")
        return shortcuts

    def _build_toml_sections(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        port: int,
        template_path: Path | None,
    ) -> dict[str, dict[str, Any]]:
        overrides = dict(slot.runtime.engine_config_overrides)
        kv_dtype = overrides.get("kv_dtype", slot.runtime.kv_quant.k.lower())
        if kv_dtype == "q8_0":
            kv_dtype = "int8"

        mmproj = (slot.runtime.mmproj_path or artifact.mmproj_path) if slot.runtime.enable_vision else None
        reasoning = (slot.reasoning_mode or "").strip().lower()
        features: dict[str, Any] = {
            "vision": bool(mmproj),
            "preserve_thinking": bool(overrides.get("preserve_thinking", True)),
        }
        if reasoning == "off":
            features["enable_thinking"] = False
        elif reasoning in {"low", "medium", "high"}:
            features["enable_thinking"] = True
            features["reasoning_effort"] = reasoning

        sections: dict[str, dict[str, Any]] = {
            "server": {
                "host": "127.0.0.1",
                "port": int(port),
                "cors": False,
                "log_level": str(overrides.get("log_level", "info")),
            },
            "model": {
                "path": str(Path(artifact.path).resolve()),
                "model_id": slot.slot_id,
                "chat_template_file": str(template_path.resolve()) if template_path else None,
                "mmproj_path": str(Path(mmproj).resolve()) if mmproj else None,
            },
            "engine": {
                "max_context": int(slot.runtime.n_ctx),
                "context_capacity": overrides.get("context_capacity", "auto"),
                "max_concurrency": int(slot.runtime.parallel),
                "kv_dtype": str(kv_dtype),
                "kv_capacity": int(slot.runtime.n_ctx),
                "cuda_graph_decode": bool(overrides.get("cuda_graph_decode", True)),
                "shared_prefix_cache": bool(overrides.get("shared_prefix_cache", True)),
            },
            "features": features,
        }

        sampler_cfg = {
            k: v
            for k, v in slot.sampler.model_dump(mode="json").items()
            if v is not None
        }
        if sampler_cfg:
            sections["sampling"] = sampler_cfg

        if spec_backend := overrides.get("speculative_backend"):
            sections["speculative"] = {
                "backend": str(spec_backend),
                "draft_tokens": int(overrides.get("draft_tokens", 3)),
                "drafter_path": str(Path(artifact.drafter_path).resolve()) if artifact.drafter_path else None,
            }
        return sections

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
        cfg_rel = "engine_config.toml"
        cfg_path = (synth_dir / cfg_rel).resolve()
        toml_text = _render_toml(self._build_toml_sections(slot, artifact, port, template_path))

        argv: list[str] = [
            str(binary_path),
            "--config",
            str(cfg_path),
            *slot.runtime.extra_args,
        ]

        env_overrides: dict[str, str] = {}
        if len(slot.placement.gpus) > 1 and not hw.p2p_ready:
            env_overrides["NCCL_P2P_DISABLE"] = "1"

        ro_binds: list[str] = [
            str(binary_path.parent.resolve()),
            str(Path(artifact.path).resolve()),
        ]
        mmproj = (slot.runtime.mmproj_path or artifact.mmproj_path) if slot.runtime.enable_vision else None
        if mmproj:
            ro_binds.append(str(Path(mmproj).resolve()))
        if artifact.drafter_path:
            ro_binds.append(str(Path(artifact.drafter_path).resolve()))
        if template_path is not None:
            ro_binds.append(str(template_path.resolve()))

        return LaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            synthesized_files={cfg_rel: toml_text},
            ro_bind_paths=list(dict.fromkeys(ro_binds)),
        )

    def build_perplexity_argv(
        self,
        perplexity_binary: Path,
        artifact: ModelArtifact,
        dataset_path: Path,
        *,
        n_ctx: int = 4096,
    ) -> list[str]:
        """Optional `ninfer-perplexity` hook for quantization quality verification."""
        return [
            str(perplexity_binary),
            "--model",
            str(Path(artifact.path).resolve()),
            "--dataset",
            str(dataset_path.resolve()),
            "--context",
            str(int(n_ctx)),
        ]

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
            return set(_FLAG_RE.findall(f"{proc.stdout}\n{proc.stderr}"))
        except Exception:
            return set()

    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult:
        checks: list[DoctorCheck] = []
        executable = binary_path.is_file() and os.access(binary_path, os.X_OK)
        checks.append(
            DoctorCheck(
                name="binary_executable",
                passed=executable,
                message=(
                    f"Binary executable at {binary_path}"
                    if executable
                    else f"Binary missing or not executable: {binary_path}"
                ),
            )
        )
        hw_ok = self.matches_hardware(hw)
        checks.append(
            DoctorCheck(
                name="hardware_match",
                passed=hw_ok,
                message=(
                    f"Hardware matches {self.component_id}"
                    if hw_ok
                    else f"Hardware does not match {self.component_id} (official requires Linux + sm_120a/sm_121a)"
                ),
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
        prefill = timings.get("prompt_per_second") or timings.get("prefill_tps")
        decode = timings.get("predicted_per_second") or timings.get("decode_tps")
        prompt_ms = timings.get("prompt_ms") or timings.get("prefill_ms")
        if prefill is None and decode is None and prompt_ms is None:
            return None
        return EngineTimings(
            prefill_tps=float(prefill) if prefill is not None else None,
            decode_tps=float(decode) if decode is not None else None,
            prompt_eval_ms=float(prompt_ms) if prompt_ms is not None else None,
        )
