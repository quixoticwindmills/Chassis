"""Tab-based plugin manifest loader, semver API gate, scoped per-plugin tokens, and ComfyUI pool template."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import PluginManifest
from chassis.core.secrets import generate_api_key
from chassis.core.workspace import Workspace

CHASSIS_CONTROL_API_VERSION = (1, 0, 0)
BUILTINS_DIR = Path(__file__).parent / "builtins"

_SEMVER_CONSTRAINT_RE = re.compile(r"(>=|<=|>|<|==)?\s*(\d+)\.(\d+)\.(\d+)")


def check_api_version_range(
    api_range: str,
    current: tuple[int, int, int] = CHASSIS_CONTROL_API_VERSION,
) -> bool:
    """Validate simple semver range expressions such as `>=1.0.0 <2.0.0`."""
    matches = _SEMVER_CONSTRAINT_RE.findall(api_range)
    if not matches:
        return True
    for op, maj, min_, pat in matches:
        ver = (int(maj), int(min_), int(pat))
        op = op or "=="
        if op == ">=" and not (current >= ver):
            return False
        if op == "<=" and not (current <= ver):
            return False
        if op == ">" and not (current > ver):
            return False
        if op == "<" and not (current < ver):
            return False
        if op == "==" and current != ver:
            return False
    return True


@dataclass
class LoadedPlugin:
    manifest: PluginManifest
    token: str
    permissions: set[str]
    manifest_path: Path | None = None

    def ui_descriptor(self) -> dict[str, Any]:
        """Return safe UI navigation metadata for the Web SPA dynamic plugin rail."""
        is_first_party = self.manifest.ui.mount_mode == "proxy_first_party"
        return {
            "id": self.manifest.id,
            "name": self.manifest.name,
            "version": self.manifest.version,
            "tab_label": self.manifest.ui.tab_label,
            "icon": self.manifest.ui.icon,
            "route": self.manifest.ui.route,
            "mount_mode": self.manifest.ui.mount_mode,
            "proxy_url": f"/plugins/{self.manifest.id}/" if is_first_party else None,
            "iframe_src": (
                f"/plugins/{self.manifest.id}/"
                if is_first_party
                else self.manifest.runtime.upstream_url
            ),
            # Untrusted/third-party plugins MUST NOT receive `allow-same-origin`!
            "iframe_sandbox": None if is_first_party else "allow-scripts allow-forms",
            "permissions": sorted(self.permissions),
        }


def build_comfyui_router_model_config(
    *,
    comfyui_cmd: str,
    gpu_pool: str = "gpu0",
    vram_mib: int = 12288,
    ttl_seconds: int = 300,
    evict_cost: int = 5,
) -> dict[str, Any]:
    """Generate the `llama-swap` model entry for ComfyUI sharing GPU pools cleanly with LLMs.

    Uses llama-swap's native `comfyui_auto` handler with `compat.ignoreWebsockets: true`
    and idle-path exclusions (`/ws`, `/api/jobs`) so open browser tabs never block GPU eviction.
    """
    return {
        "cmd": comfyui_cmd,
        "proxy": "http://127.0.0.1:${PORT}",
        "checkEndpoint": "/system_stats",
        "ttl": int(ttl_seconds),
        "evictCost": int(evict_cost),
        "capacities": {gpu_pool: int(vram_mib)},
        "compat": {
            "ignoreWebsockets": True,
        },
        "idleExclusions": ["/ws", "/api/jobs"],
        "handler": "comfyui_auto",
    }


def load_builtin_manifest(plugin_id: str) -> PluginManifest:
    path = BUILTINS_DIR / f"{plugin_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Built-in plugin manifest {plugin_id!r} not found")
    return PluginManifest.model_validate(read_json(path))


class PluginManager:
    """Loads `plugin.json` manifests, validates API ranges, and mints scoped per-plugin Bearer tokens."""

    def __init__(
        self,
        workspace: Workspace,
        token_registry: dict[str, set[str]],
    ) -> None:
        self.workspace = workspace
        self.token_registry = token_registry
        self._plugins: dict[str, LoadedPlugin] = {}

    def load_all(self) -> list[LoadedPlugin]:
        """Scan `CHASSIS_HOME/config/plugins/` for manifests and register scoped tokens."""
        # Clear previously registered tokens owned by this manager
        for prev in self._plugins.values():
            self.token_registry.pop(prev.token, None)
        self._plugins.clear()

        plugins_dir = self.workspace.plugins_dir
        if not plugins_dir.is_dir():
            return []

        manifest_files = sorted(
            [*plugins_dir.glob("*.json"), *plugins_dir.glob("*/plugin.json")]
        )
        for path in manifest_files:
            try:
                manifest = PluginManifest.model_validate(read_json(path))
            except Exception:
                continue
            if not check_api_version_range(manifest.chassis_api_range):
                continue
            self.register_manifest(manifest, manifest_path=path)

        return list(self._plugins.values())

    def register_manifest(
        self,
        manifest: PluginManifest,
        *,
        manifest_path: Path | None = None,
        persist: bool = False,
    ) -> LoadedPlugin:
        if not check_api_version_range(manifest.chassis_api_range):
            raise ValueError(
                f"Plugin {manifest.id!r} requires Chassis API {manifest.chassis_api_range}, "
                f"incompatible with {CHASSIS_CONTROL_API_VERSION}"
            )
        if manifest.id in self._plugins:
            old = self._plugins[manifest.id]
            self.token_registry.pop(old.token, None)

        if persist:
            self.workspace.ensure_layout()
            dest = self.workspace.plugins_dir / f"{manifest.id}.json"
            atomic_write_json(dest, manifest.model_dump(mode="json"))
            manifest_path = dest

        token = generate_api_key(f"chs_plg_{manifest.id}_")
        perms = set(manifest.permissions)
        loaded = LoadedPlugin(
            manifest=manifest,
            token=token,
            permissions=perms,
            manifest_path=manifest_path,
        )
        self._plugins[manifest.id] = loaded
        self.token_registry[token] = perms
        return loaded

    def get(self, plugin_id: str) -> LoadedPlugin | None:
        return self._plugins.get(plugin_id)

    def list_plugins(self) -> list[LoadedPlugin]:
        return list(self._plugins.values())

    def uninstall(self, plugin_id: str) -> bool:
        loaded = self._plugins.pop(plugin_id, None)
        if loaded is None:
            return False
        self.token_registry.pop(loaded.token, None)
        if loaded.manifest_path and loaded.manifest_path.exists():
            loaded.manifest_path.unlink(missing_ok=True)
        return True
