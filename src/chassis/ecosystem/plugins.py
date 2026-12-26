"""Tab-based plugin manifest loader, semver API gate, scoped per-plugin tokens, and ComfyUI pool template."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import PluginManifest
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.secrets import generate_api_key
from chassis.core.workspace import Workspace

CHASSIS_CONTROL_API_VERSION = (1, 0, 0)
BUILTINS_DIR = Path(__file__).parent / "builtins"

_SEMVER_CONSTRAINT_RE = re.compile(r"^(>=|<=|>|<|==)?(\d+)\.(\d+)\.(\d+)$")
_ALLOWED_UPSTREAM_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def validate_plugin_upstream_url(url: str, *, daemon_port: int | None = None) -> str:
    """Validate that a plugin upstream URL is strictly loopback HTTP and not self-targeting."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Plugin upstream_url must not be empty")
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "http":
        raise ValueError(f"Plugin upstream_url must use http scheme, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Plugin upstream_url must not include credentials")
    hostname = (parsed.hostname or "").lower()
    if hostname not in _ALLOWED_UPSTREAM_HOSTS:
        raise ValueError(
            f"Plugin upstream_url host {hostname!r} is forbidden; only loopback hosts are allowed"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in plugin upstream_url: {raw!r}") from exc
    if port is None:
        port = 80
    if daemon_port is not None and port == daemon_port:
        raise ValueError(
            f"Plugin upstream_url port {port} cannot target the Chassis daemon port"
        )
    return raw


def check_api_version_range(
    api_range: str,
    current: tuple[int, int, int] = CHASSIS_CONTROL_API_VERSION,
) -> bool:
    """Validate simple semver range expressions such as `>=1.0.0 <2.0.0` (fail-closed)."""
    if not isinstance(api_range, str) or not api_range.strip():
        return False
    # Normalize optional whitespace between operator and version (e.g. `>= 1.0.0`)
    normalized = re.sub(r"(>=|<=|>|<|==)\s+(\d)", r"\1\2", api_range.strip())
    tokens = normalized.split()
    if not tokens:
        return False
    for tok in tokens:
        m = _SEMVER_CONSTRAINT_RE.fullmatch(tok)
        if m is None:
            return False
        op, maj, min_, pat = m.groups()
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
        "evict_cost": int(evict_cost),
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

    def _tokens_path(self) -> Path:
        return self.workspace.config_dir / "plugin_tokens.json"

    def _load_persisted_tokens(self) -> dict[str, str]:
        path = self._tokens_path()
        if not path.is_file():
            return {}
        try:
            raw = read_json(path)
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v}
        except Exception:
            pass
        return {}

    def _save_persisted_tokens(self) -> None:
        self.workspace.ensure_layout()
        tokens = {pid: loaded.token for pid, loaded in sorted(self._plugins.items())}
        atomic_write_json(self._tokens_path(), tokens, mode=0o600)

    def load_all(self, *, daemon_port: int | None = None) -> list[LoadedPlugin]:
        """Scan `CHASSIS_HOME/config/plugins/` for manifests and register scoped tokens."""
        # Clear previously registered tokens owned by this manager
        for prev in self._plugins.values():
            self.token_registry.pop(prev.token, None)
        self._plugins.clear()

        plugins_dir = self.workspace.plugins_dir
        if not plugins_dir.is_dir():
            return []

        persisted = self._load_persisted_tokens()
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
            try:
                self.register_manifest(
                    manifest,
                    manifest_path=path,
                    daemon_port=daemon_port,
                    existing_token=persisted.get(manifest.id),
                )
            except ValueError:
                continue

        return list(self._plugins.values())

    def register_manifest(
        self,
        manifest: PluginManifest,
        *,
        manifest_path: Path | None = None,
        persist: bool = False,
        daemon_port: int | None = None,
        existing_token: str | None = None,
    ) -> LoadedPlugin:
        validate_safe_segment(manifest.id, field_name="plugin_id", allow_dot_inside=False)
        if not check_api_version_range(manifest.chassis_api_range):
            raise ValueError(
                f"Plugin {manifest.id!r} requires Chassis API {manifest.chassis_api_range}, "
                f"incompatible with {CHASSIS_CONTROL_API_VERSION}"
            )
        if manifest.runtime.upstream_url is not None:
            validate_plugin_upstream_url(manifest.runtime.upstream_url, daemon_port=daemon_port)
        if manifest.id in self._plugins:
            old = self._plugins[manifest.id]
            self.token_registry.pop(old.token, None)

        if persist:
            self.workspace.ensure_layout()
            dest = safe_resolve_under(self.workspace.plugins_dir, f"{manifest.id}.json")
            atomic_write_json(dest, manifest.model_dump(mode="json"))
            manifest_path = dest

        token = existing_token or generate_api_key(f"chs_plg_{manifest.id}_")
        perms = set(manifest.permissions)
        loaded = LoadedPlugin(
            manifest=manifest,
            token=token,
            permissions=perms,
            manifest_path=manifest_path,
        )
        self._plugins[manifest.id] = loaded
        self.token_registry[token] = perms
        if persist or existing_token is None:
            self._save_persisted_tokens()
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
        self._save_persisted_tokens()
        return True
