"""ExLlamaV3 (TabbyAPI) adapter running inside a confined `uv`-managed venv in CHASSIS_HOME/data/venvs."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml

from chassis.core.models import HardwareProfile, ModelArtifact, SlotConfig
from chassis.core.workspace import Workspace
from chassis.engines.base import DoctorCheck, DoctorResult, EngineTimings, LaunchSpec

_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z0-9])(?=\s|,|$|=)")

_KV_TO_TABBY_CACHE: dict[str, str] = {
    "f16": "FP16",
    "fp16": "FP16",
    "q8_0": "Q8",
    "int8": "Q8",
    "q6_k": "Q6",
    "q4_0": "Q4",
}


class ExLlamaV3Adapter:
    """Adapter for ExLlamaV3 via TabbyAPI (EXL3 weights, 2-8 bit KV quant, PEFT LoRAs, `useModelName`)."""

    family: str = "exllamav3"
    variant: str = "tabbyapi"
    supported_formats: tuple[Literal["gguf", "basalt", "ninfer", "strata", "exl3", "safetensors"], ...] = (
        "exl3",
    )
    protocols: tuple[Literal["openai", "anthropic"], ...] = ("openai",)
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"] = (
        "stateful_exclusive"
    )
    requires_integer_cuda_mask: bool = False
    check_endpoint: str = "/v1/models"

    @property
    def component_id(self) -> str:
        return f"{self.family}:{self.variant}"

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        return any((g.sm_major, g.sm_minor) >= (7, 5) for g in hw.gpus)

    def upstream_model_name(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None:
        # TabbyAPI validates the requested `model` against the loaded model directory name;
        # llama-swap rewrites incoming requests via `useModelName`.
        return artifact.name

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = list(slot.runtime.quality_shortcuts)
        kv_k = slot.runtime.kv_quant.k.lower()
        if kv_k in {"q4_0", "q4", "2bit", "3bit"} and f"kv_quant:{kv_k}" not in shortcuts:
            shortcuts.append(f"kv_quant:{kv_k}")
        return shortcuts

    def build_uv_venv_plan(self, workspace: Workspace, python_version: str = "3.12") -> dict[str, Any]:
        """Return the confined `uv` venv provisioning command and environment inside CHASSIS_HOME."""
        venv_dir = workspace.venvs_dir / "exllamav3-tabbyapi"
        return {
            "venv_dir": str(venv_dir),
            "create_argv": ["uv", "venv", "--python", python_version, str(venv_dir)],
            "env": workspace.uv_env(),
        }

    def _build_tabby_yaml(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        port: int,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> dict[str, Any]:
        overrides = dict(slot.runtime.engine_config_overrides)
        model_path = Path(artifact.path).resolve()
        cache_mode = overrides.get(
            "cache_mode",
            _KV_TO_TABBY_CACHE.get(slot.runtime.kv_quant.k.lower(), "Q8"),
        )
        # TabbyAPI requires cache_size to be a multiple of 256
        cache_size = max(256, (int(slot.runtime.n_ctx) // 256) * 256)

        model_cfg: dict[str, Any] = {
            "model_dir": str(model_path.parent),
            "model_name": model_path.name,
            "max_seq_len": int(slot.runtime.n_ctx),
            "cache_size": cache_size,
            "cache_mode": str(cache_mode),
        }
        if template_path is not None:
            model_cfg["prompt_template"] = str(template_path.resolve())
        mmproj = (slot.runtime.mmproj_path or artifact.mmproj_path) if slot.runtime.enable_vision else None
        if mmproj:
            model_cfg["vision"] = True
            model_cfg["mmproj_path"] = str(Path(mmproj).resolve())
        reasoning = (slot.reasoning_mode or "").strip().lower()
        if reasoning == "off":
            model_cfg["enable_thinking"] = False
        elif reasoning in {"low", "medium", "high"}:
            model_cfg["enable_thinking"] = True
            model_cfg["reasoning_effort"] = reasoning
        if slot.placement.offload_strategy == "moe_ram_offload":
            model_cfg["cpu_moe_arena_mib"] = int(overrides.get("cpu_moe_arena_mib", 16384))
        if "gpu_split" in overrides:
            model_cfg["gpu_split"] = overrides["gpu_split"]
        if lora_paths:
            first_lora = lora_paths[sorted(lora_paths)[0]].resolve()
            model_cfg["lora_dir"] = str(first_lora.parent)
            model_cfg["loras"] = [{"name": first_lora.name, "scaling": 1.0}]

        cfg: dict[str, Any] = {
            "network": {
                "host": "127.0.0.1",
                "port": int(port),
                "disable_auth": True,
            },
            "logging": {
                "generation_logging": False,
            },
            "model": model_cfg,
            "exllamav3": {
                "max_seq_len": int(slot.runtime.n_ctx),
                "cache_size": cache_size,
                "cache_mode": str(cache_mode),
            },
        }
        sampler_cfg = {
            k: v
            for k, v in slot.sampler.model_dump(mode="json").items()
            if v is not None
        }
        if sampler_cfg:
            cfg["sampling"] = sampler_cfg
        return cfg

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
        cfg_rel = "config.yml"
        cfg_path = (synth_dir / cfg_rel).resolve()
        cfg_dict = self._build_tabby_yaml(slot, artifact, port, template_path, lora_paths)
        yaml_text = yaml.safe_dump(cfg_dict, sort_keys=False)

        argv: list[str] = [
            str(binary_path),
            "--config",
            str(cfg_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *slot.runtime.extra_args,
        ]

        env_overrides: dict[str, str] = {"TABBY_CONFIG": str(cfg_path)}
        if len(slot.placement.gpus) > 1 and not hw.p2p_ready:
            env_overrides["NCCL_P2P_DISABLE"] = "1"

        ro_binds: list[str] = [
            str(binary_path.parent.resolve()),
            str(Path(artifact.path).resolve()),
        ]
        mmproj = (slot.runtime.mmproj_path or artifact.mmproj_path) if slot.runtime.enable_vision else None
        if mmproj:
            ro_binds.append(str(Path(mmproj).resolve()))
        if template_path is not None:
            ro_binds.append(str(template_path.resolve()))
        for idx in sorted(lora_paths):
            ro_binds.append(str(lora_paths[idx].resolve()))

        return LaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            synthesized_files={cfg_rel: yaml_text},
            ro_bind_paths=list(dict.fromkeys(ro_binds)),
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
                    f"TabbyAPI entrypoint executable at {binary_path}"
                    if executable
                    else f"TabbyAPI entrypoint missing or not executable: {binary_path}"
                ),
            )
        )
        hw_ok = self.matches_hardware(hw)
        checks.append(
            DoctorCheck(
                name="hardware_match",
                passed=hw_ok,
                message=(
                    "CUDA GPU matches ExLlamaV3 requirements"
                    if hw_ok
                    else "No compatible CUDA GPU (sm_75+) detected for ExLlamaV3"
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
        # TabbyAPI exposes optional timings under `usage` or `timings`
        timings = payload.get("timings")
        if isinstance(timings, dict):
            return EngineTimings(
                prefill_tps=float(timings["prompt_per_second"]) if "prompt_per_second" in timings else None,
                decode_tps=float(timings["predicted_per_second"]) if "predicted_per_second" in timings else None,
                prompt_eval_ms=float(timings["prompt_ms"]) if "prompt_ms" in timings else None,
            )
        return None
