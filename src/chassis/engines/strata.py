"""Strata engine family adapters (Strata, PolyStrata, pancake-strata, UnbiasedStrata, Strata:Basalt)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from chassis.core.models import HardwareProfile, ModelArtifact, SlotConfig
from chassis.engines.base import DoctorCheck, DoctorResult, EngineTimings, LaunchSpec

_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z0-9])(?=\s|,|$|=)")


def _parse_cuda_major(cuda_version: str | None) -> int:
    if not cuda_version:
        return 0
    try:
        return int(cuda_version.split(".", 1)[0])
    except ValueError:
        return 0


class StrataAdapter:
    """Adapter for niko1221/strata and community forks (PolyStrata, pancake-strata, UnbiasedStrata)."""

    family: str = "strata"
    variant: str = "baseline"
    protocols: tuple[Literal["openai", "anthropic"], ...] = ("openai", "anthropic")
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"] = (
        "static_slot_only"
    )
    requires_integer_cuda_mask: bool = False
    check_endpoint: str = "/health"

    def __init__(self, variant: str = "baseline") -> None:
        self.variant = variant

    @property
    def component_id(self) -> str:
        return f"{self.family}:{self.variant}"

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        # Strata supports NVIDIA RTX 20 series (Turing sm_75) and newer
        return any((g.sm_major, g.sm_minor) >= (7, 5) for g in hw.gpus)

    def upstream_model_name(self, slot: SlotConfig, artifact: ModelArtifact) -> str | None:
        return slot.slot_id

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = list(slot.runtime.quality_shortcuts)
        overrides = slot.runtime.engine_config_overrides
        extra = slot.runtime.extra_args

        if (
            overrides.get("tail_skip")
            or overrides.get("route_tail_skip")
            or "--route-tail-skip" in extra
        ) and "tail_skip" not in shortcuts:
            shortcuts.append("tail_skip")
        if overrides.get("thinking_loop_guard") and "thinking_loop_guard" not in shortcuts:
            shortcuts.append("thinking_loop_guard")
        kv_k = slot.runtime.kv_quant.k.lower()
        if kv_k in {"int8", "fp8", "q4_0"} and f"kv_quant:{kv_k}" not in shortcuts:
            shortcuts.append(f"kv_quant:{kv_k}")
        return shortcuts

    def _build_json_config(
        self,
        slot: SlotConfig,
        artifact: ModelArtifact,
        port: int,
        hw: HardwareProfile,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> dict[str, Any]:
        overrides = dict(slot.runtime.engine_config_overrides)
        model_entry: dict[str, Any] = {
            "model": str(Path(artifact.path).resolve()),
            "alias": slot.slot_id,
            "kv": slot.runtime.kv_quant.k,
            "max-context": int(slot.runtime.n_ctx),
            "parallel": int(slot.runtime.parallel),
        }
        if template_path is not None:
            model_entry["chat-template-file"] = str(template_path.resolve())
        if artifact.mmproj_path:
            model_entry["vision"] = "dynamic"
            model_entry["mmproj"] = str(Path(artifact.mmproj_path).resolve())
        if artifact.drafter_path:
            model_entry["drafter"] = str(Path(artifact.drafter_path).resolve())
        if lora_paths and self.lora_capability != "none":
            first_idx = sorted(lora_paths)[0]
            model_entry["lora"] = str(lora_paths[first_idx].resolve())
        if overrides.get("route_tail_skip") is not None:
            model_entry["route-tail-skip"] = overrides["route_tail_skip"]
        elif overrides.get("tail_skip"):
            model_entry["route-tail-skip"] = True
        if overrides.get("thinking_loop_guard"):
            model_entry["thinking-loop-guard"] = overrides["thinking_loop_guard"]

        engine_cfg: dict[str, Any] = {
            "release-vram-commit": True,
            "offload-strategy": slot.placement.offload_strategy,
            "ram-reserve-mib": int(overrides.get("ram_reserve_mib", 4096)),
        }
        if slot.placement.offload_strategy == "tiered_ssd_offload":
            engine_cfg["tiered-disk-offload"] = True
            if "ssd_cache_dir" in overrides:
                engine_cfg["ssd-cache-dir"] = str(overrides["ssd_cache_dir"])

        # Merge any custom top-level engine overrides cleanly
        if isinstance(overrides.get("engine"), dict):
            engine_cfg.update(overrides["engine"])

        return {
            "version": 2,
            "models": [model_entry],
            "engine": engine_cfg,
            "server": {
                "host": "127.0.0.1",
                "port": int(port),
            },
        }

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
        cfg_rel = "engine_config.json"
        cfg_path = (synth_dir / cfg_rel).resolve()
        cfg_dict = self._build_json_config(slot, artifact, port, hw, template_path, lora_paths)
        cfg_text = json.dumps(cfg_dict, indent=2) + "\n"

        argv: list[str] = [
            str(binary_path),
            "serve",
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
        if artifact.mmproj_path:
            ro_binds.append(str(Path(artifact.mmproj_path).resolve()))
        if artifact.drafter_path:
            ro_binds.append(str(Path(artifact.drafter_path).resolve()))
        if template_path is not None:
            ro_binds.append(str(template_path.resolve()))
        for idx in sorted(lora_paths):
            ro_binds.append(str(lora_paths[idx].resolve()))

        return LaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            synthesized_files={cfg_rel: cfg_text},
            ro_bind_paths=list(dict.fromkeys(ro_binds)),
        )

    def list_supported_flags(self, binary_path: Path) -> set[str]:
        if not binary_path.exists():
            return set()
        try:
            proc = subprocess.run(
                [str(binary_path), "serve", "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            combined = f"{proc.stdout}\n{proc.stderr}"
            flags = set(_FLAG_RE.findall(combined))
            if not flags:
                proc2 = subprocess.run(
                    [str(binary_path), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                flags = set(_FLAG_RE.findall(f"{proc2.stdout}\n{proc2.stderr}"))
            return flags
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
                    else f"Hardware does not satisfy {self.component_id} GPU predicate"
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
        prompt_ms = timings.get("prompt_ms") or timings.get("prompt_eval_ms")
        if prefill is None and decode is None and prompt_ms is None:
            return None
        return EngineTimings(
            prefill_tps=float(prefill) if prefill is not None else None,
            decode_tps=float(decode) if decode is not None else None,
            prompt_eval_ms=float(prompt_ms) if prompt_ms is not None else None,
        )


class BasaltAdapter(StrataAdapter):
    """Blackwell-specialized Strata variant (jesdga95/basalt, sm_120, NVFP4, CUDA 13 cuBLAS)."""

    protocols: tuple[Literal["openai", "anthropic"], ...] = ("openai",)
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_slot_only"] = "none"

    def __init__(self) -> None:
        super().__init__(variant="basalt")

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        return any(g.sm_major == 12 and g.sm_minor == 0 for g in hw.gpus)

    def active_quality_shortcuts(self, slot: SlotConfig) -> list[str]:
        shortcuts = super().active_quality_shortcuts(slot)
        if "nvfp4" not in [s.lower() for s in shortcuts]:
            shortcuts.append("quant:nvfp4")
        return shortcuts

    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult:
        base = await super().doctor(binary_path, hw)
        checks = list(base.checks)

        cuda_major = _parse_cuda_major(hw.cuda_version)
        cuda13_ok = cuda_major >= 13
        checks.append(
            DoctorCheck(
                name="cuda13_cublas",
                passed=cuda13_ok,
                message=(
                    f"CUDA {hw.cuda_version} satisfies Basalt CUDA 13 cuBLAS requirement"
                    if cuda13_ok
                    else f"Basalt requires CUDA 13+ cuBLAS (detected CUDA {hw.cuda_version})"
                ),
                remediation=None if cuda13_ok else "Upgrade NVIDIA driver/CUDA runtime to CUDA 13+.",
            )
        )

        # Invoke native `basalt doctor` diagnostic command when binary is executable
        if binary_path.is_file() and os.access(binary_path, os.X_OK):
            try:
                proc = subprocess.run(
                    [str(binary_path), "doctor"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                checks.append(
                    DoctorCheck(
                        name="native_basalt_doctor",
                        passed=proc.returncode == 0,
                        message=(proc.stdout.strip() or proc.stderr.strip() or f"exit={proc.returncode}")[:240],
                        remediation=None if proc.returncode == 0 else "Inspect `basalt doctor` output.",
                    )
                )
            except Exception as exc:
                checks.append(
                    DoctorCheck(
                        name="native_basalt_doctor",
                        passed=False,
                        message=f"Failed to execute basalt doctor: {exc}",
                    )
                )

        healthy = all(c.passed for c in checks)
        return DoctorResult(
            healthy=healthy,
            summary=f"{self.component_id} doctor {'passed' if healthy else 'failed'}",
            checks=checks,
        )
