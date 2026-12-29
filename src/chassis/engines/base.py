"""Frozen Phase 0 EngineAdapter protocol and launch/diagnostic types."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from chassis.core.models import ArtifactFormat, HardwareProfile, ModelArtifact, RunConfig


class LaunchSpec(BaseModel):
    """Concrete execution specification emitted by an EngineAdapter for chassis _worker."""

    argv: list[str]
    env_overrides: dict[str, str] = Field(default_factory=dict)
    synthesized_files: dict[str, str] = Field(default_factory=dict)
    ro_bind_paths: list[str] = Field(default_factory=list)
    working_dir: str | None = None


class DoctorCheck(BaseModel):
    name: str
    passed: bool
    message: str
    remediation: str | None = None


class DoctorResult(BaseModel):
    healthy: bool
    summary: str
    checks: list[DoctorCheck] = Field(default_factory=list)


class EngineTimings(BaseModel):
    prefill_tps: float | None = None
    decode_tps: float | None = None
    prompt_eval_ms: float | None = None


@runtime_checkable
class EngineAdapter(Protocol):
    family: str  # "llama.cpp" | "strata" | "ninfer" | "exllamav3"
    variant: str  # "baseline" | "llamAmpere" | "basalt" | ...
    supported_formats: tuple[ArtifactFormat, ...]
    protocols: tuple[Literal["openai", "anthropic"], ...]
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_config_only"]
    requires_integer_cuda_mask: bool  # False -> CUDA_VISIBLE_DEVICES=GPU-<uuid>
    check_endpoint: str  # e.g. "/health" or "/v1/models"
    dynamic_kv_allocation: bool = False

    def matches_hardware(self, hw: HardwareProfile) -> bool: ...

    def upstream_model_name(self, config: RunConfig, artifact: ModelArtifact) -> str | None: ...

    def active_quality_shortcuts(self, config: RunConfig) -> list[str]: ...

    def build_launch_spec(
        self,
        config: RunConfig,
        artifact: ModelArtifact,
        binary_path: Path,
        port: int,
        hw: HardwareProfile,
        synth_dir: Path,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> LaunchSpec: ...

    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult: ...

    def extract_engine_timings(self, payload: dict[str, Any]) -> EngineTimings | None: ...

    def list_supported_flags(self, binary_path: Path) -> set[str]: ...
