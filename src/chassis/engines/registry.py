"""Engine adapter registry with hardware-predicate filtering across all v1.0 engine families."""

from __future__ import annotations

from chassis.core.models import HardwareProfile
from chassis.engines.base import EngineAdapter
from chassis.engines.exllamav3 import ExLlamaV3Adapter
from chassis.engines.llama_cpp import (
    LlamaCppAdapter,
    LlamaCppCustomAdapter,
    LlamAmpereAdapter,
)
from chassis.engines.ninfer import NInferAdapter
from chassis.engines.strata import BasaltAdapter, BasaltAmpereAdapter, StrataAdapter


class EngineRegistry:
    """Resolves `family:variant` engine components and filters by host hardware."""

    def __init__(self) -> None:
        self._adapters: dict[str, EngineAdapter] = {}

    def register(self, adapter: EngineAdapter) -> None:
        key = f"{adapter.family}:{adapter.variant}"
        self._adapters[key] = adapter

    def get(self, component_id: str) -> EngineAdapter:
        if component_id in self._adapters:
            return self._adapters[component_id]
        if ":" not in component_id and f"{component_id}:baseline" in self._adapters:
            return self._adapters[f"{component_id}:baseline"]
        if component_id.startswith("llama.cpp:") and "llama.cpp:custom" in self._adapters:
            return self._adapters["llama.cpp:custom"]
        if component_id.startswith("strata:") and "strata:baseline" in self._adapters:
            return self._adapters["strata:baseline"]
        if component_id.startswith("ninfer:") and "ninfer:community" in self._adapters:
            return self._adapters["ninfer:community"]
        raise KeyError(f"Unknown engine component: {component_id!r}")

    def list_all(self) -> list[EngineAdapter]:
        return list(self._adapters.values())

    def matching_hardware(self, hw: HardwareProfile) -> list[EngineAdapter]:
        return [adapter for adapter in self._adapters.values() if adapter.matches_hardware(hw)]


def build_default_registry() -> EngineRegistry:
    """Build the registry containing all v1.0 engine families and hardware-predicated variants."""
    registry = EngineRegistry()
    # llama.cpp family
    registry.register(LlamaCppAdapter())
    registry.register(LlamAmpereAdapter())
    registry.register(LlamaCppCustomAdapter())
    # Strata family
    registry.register(StrataAdapter(variant="baseline"))
    registry.register(StrataAdapter(variant="PolyStrata"))
    registry.register(StrataAdapter(variant="pancake-strata"))
    registry.register(StrataAdapter(variant="UnbiasedStrata"))
    registry.register(BasaltAdapter())
    registry.register(BasaltAmpereAdapter())
    # NInfer family
    registry.register(NInferAdapter(variant="official"))
    registry.register(NInferAdapter(variant="community"))
    # ExLlamaV3 (TabbyAPI)
    registry.register(ExLlamaV3Adapter())
    return registry
