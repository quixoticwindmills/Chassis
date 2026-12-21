"""Engine adapter registry with hardware-predicate filtering."""

from __future__ import annotations

from chassis.core.models import HardwareProfile
from chassis.engines.base import EngineAdapter
from chassis.engines.llama_cpp import (
    LlamaCppAdapter,
    LlamaCppCustomAdapter,
    LlamAmpereAdapter,
)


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
        # Allow bare family name to resolve to `:baseline`
        if ":" not in component_id and f"{component_id}:baseline" in self._adapters:
            return self._adapters[f"{component_id}:baseline"]
        # Allow custom user llama.cpp forks (`llama.cpp:my-fork`) to use custom adapter
        if component_id.startswith("llama.cpp:") and "llama.cpp:custom" in self._adapters:
            return self._adapters["llama.cpp:custom"]
        raise KeyError(f"Unknown engine component: {component_id!r}")

    def list_all(self) -> list[EngineAdapter]:
        return list(self._adapters.values())

    def matching_hardware(self, hw: HardwareProfile) -> list[EngineAdapter]:
        return [adapter for adapter in self._adapters.values() if adapter.matches_hardware(hw)]


def build_default_registry() -> EngineRegistry:
    """Build the registry containing all built-in engine adapters."""
    registry = EngineRegistry()
    registry.register(LlamaCppAdapter())
    registry.register(LlamAmpereAdapter())
    registry.register(LlamaCppCustomAdapter())
    return registry
