"""Declarative EngineRegistry with layered built-in + engines.d/ loading and in-place hot-reload."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from chassis.core.models import HardwareProfile
from chassis.engines.base import EngineAdapter
from chassis.engines.declarative import DeclarativeEngineAdapter
from chassis.engines.manifest import (
    ComponentManifest,
    EngineManifest,
    load_builtin_raw_manifests,
    load_user_raw_manifests,
    resolve_component_manifests,
    resolve_engine_manifests,
)

if TYPE_CHECKING:
    from chassis.core.workspace import Workspace


class EngineRegistry:
    """Resolves `family:variant` engine manifests and component manifests with in-place reload."""

    def __init__(
        self,
        *,
        workspace: Workspace | None = None,
        allow_python_hooks: bool = False,
    ) -> None:
        self._workspace = workspace
        self._allow_python_hooks = allow_python_hooks
        self._adapters: dict[str, EngineAdapter] = {}
        self._manifests: dict[str, EngineManifest] = {}
        self._components: dict[str, ComponentManifest] = {}
        self._sources: dict[str, list[str]] = {}

    def register(self, adapter: EngineAdapter) -> None:
        key = f"{adapter.family}:{adapter.variant}"
        self._adapters[key] = adapter
        if isinstance(adapter, DeclarativeEngineAdapter):
            self._manifests[key] = adapter.manifest
            self._sources[key] = list(adapter.source_files)

    def reload(
        self,
        *,
        workspace: Workspace | None = None,
        allow_python_hooks: bool | None = None,
    ) -> None:
        """Reload built-in + engines.d/ manifests and atomically swap internal maps in-place."""
        if workspace is not None:
            self._workspace = workspace
        if allow_python_hooks is not None:
            self._allow_python_hooks = allow_python_hooks

        builtin_components, builtin_engines = load_builtin_raw_manifests()
        user_engines = (
            load_user_raw_manifests(self._workspace.engines_dir)
            if self._workspace is not None
            else {}
        )
        new_components = resolve_component_manifests(builtin_components)
        new_manifests, new_sources = resolve_engine_manifests(builtin_engines, user_engines)

        ws_root: Path | None = self._workspace.root if self._workspace is not None else None
        new_adapters: dict[str, EngineAdapter] = {
            mid: DeclarativeEngineAdapter(
                manifest,
                source_files=new_sources.get(mid, []),
                workspace_root=ws_root,
                allow_python_hooks=self._allow_python_hooks,
            )
            for mid, manifest in new_manifests.items()
        }

        # Atomic in-place swap so shared references (UpdateManager, LeaseManager, DaemonState) never go stale
        self._components.clear()
        self._components.update(new_components)
        self._manifests.clear()
        self._manifests.update(new_manifests)
        self._sources.clear()
        self._sources.update(new_sources)
        self._adapters.clear()
        self._adapters.update(new_adapters)

    @classmethod
    def load(
        cls,
        workspace: Workspace | None = None,
        *,
        allow_python_hooks: bool = False,
    ) -> EngineRegistry:
        registry = cls(workspace=workspace, allow_python_hooks=allow_python_hooks)
        registry.reload()
        return registry

    def get(self, component_id: str) -> EngineAdapter:
        if component_id in self._adapters:
            return self._adapters[component_id]
        if ":" not in component_id and f"{component_id}:baseline" in self._adapters:
            return self._adapters[f"{component_id}:baseline"]
        if component_id.startswith("llama.cpp:") and "llama.cpp:custom" in self._adapters:
            return self._adapters["llama.cpp:custom"]
        raise KeyError(f"Unknown engine component: {component_id!r}")

    def get_manifest(self, component_id: str) -> EngineManifest:
        adapter = self.get(component_id)
        key = f"{adapter.family}:{adapter.variant}"
        if key in self._manifests:
            return self._manifests[key]
        if isinstance(adapter, DeclarativeEngineAdapter):
            return adapter.manifest
        raise KeyError(f"No EngineManifest registered for {component_id!r}")

    def get_component(self, component_id: str) -> ComponentManifest:
        if component_id in self._components:
            return self._components[component_id]
        return self.get_manifest(component_id)

    def get_sources(self, component_id: str) -> list[str]:
        adapter = self.get(component_id)
        key = f"{adapter.family}:{adapter.variant}"
        return list(self._sources.get(key, []))

    def list_all(self) -> list[EngineAdapter]:
        return list(self._adapters.values())

    def list_manifests(self) -> list[EngineManifest]:
        return list(self._manifests.values())

    def list_components(self) -> list[ComponentManifest]:
        return [*self._components.values(), *self._manifests.values()]

    def matching_hardware(self, hw: HardwareProfile) -> list[EngineAdapter]:
        return [adapter for adapter in self._adapters.values() if adapter.matches_hardware(hw)]

    def default_engines_for_hardware(self, hw: HardwareProfile) -> list[str]:
        """Return manifest IDs with `default_on_match: true` matching host hardware, ranked by priority."""
        matched: list[EngineManifest] = []
        for mid, manifest in self._manifests.items():
            if not manifest.default_on_match:
                continue
            adapter = self._adapters.get(mid)
            if adapter is not None and adapter.matches_hardware(hw):
                matched.append(manifest)
        matched.sort(key=lambda m: (-m.priority, m.id))
        return [m.id for m in matched]

    def get_repo(self, component_id: str) -> str | None:
        try:
            comp = self.get_component(component_id)
            return comp.provisioning.repo
        except KeyError:
            return None

    def kv_bits_for_engine(self, kv_name: str, engine_component: str | None = None) -> float | None:
        """Look up per-engine KV bits-per-element (resolving aliases), or search all manifests if unspecified."""
        raw = (kv_name or "").strip().lower()
        if not raw:
            return None
        if engine_component:
            try:
                manifest = self.get_manifest(engine_component)
                norm = manifest.normalize_kv(raw)
                for k, bits in manifest.memory.kv_bits_per_element.items():
                    if k.lower() == norm.lower() or k.lower() == raw:
                        return float(bits)
            except KeyError:
                pass
        # Fallback across all loaded manifests
        for manifest in self._manifests.values():
            norm = manifest.memory.kv_aliases.get(raw, raw)
            for k, bits in manifest.memory.kv_bits_per_element.items():
                if k.lower() == raw or k.lower() == norm.lower():
                    return float(bits)
        return None


def build_registry(
    workspace: Workspace | None = None,
    *,
    allow_python_hooks: bool = False,
) -> EngineRegistry:
    """Build the declarative EngineRegistry from built-in manifests + optional workspace engines.d/."""
    return EngineRegistry.load(workspace, allow_python_hooks=allow_python_hooks)


def build_default_registry(workspace: Workspace | None = None) -> EngineRegistry:
    """Backwards-compatible alias for `build_registry(workspace)`."""
    return build_registry(workspace)
