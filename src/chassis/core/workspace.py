"""Confined CHASSIS_HOME workspace layout and uv environment helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from chassis.core.models import UpstreamLock


class WorkspaceError(RuntimeError):
    """Raised when workspace path resolution or confinement invariants fail."""


class Workspace:
    """Manages the self-contained CHASSIS_HOME directory layout."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is not None:
            resolved = Path(root).expanduser().resolve()
        elif env_home := os.environ.get("CHASSIS_HOME"):
            resolved = Path(env_home).expanduser().resolve()
        else:
            resolved = (Path.home() / ".chassis").resolve()
        self.root: Path = resolved

    # ------------------------------------------------------------------
    # Config paths
    # ------------------------------------------------------------------
    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def hardware_json(self) -> Path:
        return self.config_dir / "hardware.json"

    @property
    def settings_json(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def slots_dir(self) -> Path:
        return self.config_dir / "slots.d"

    @property
    def roles_yaml(self) -> Path:
        return self.config_dir / "roles.yaml"

    @property
    def model_families_json(self) -> Path:
        return self.config_dir / "model_families.json"

    @property
    def upstream_lock_json(self) -> Path:
        return self.config_dir / "upstream.lock.json"

    @property
    def recovery_journal_json(self) -> Path:
        return self.config_dir / "recovery_journal.json"

    @property
    def llama_swap_yaml(self) -> Path:
        return self.config_dir / "llama-swap.yaml"

    @property
    def llama_swap_pending_yaml(self) -> Path:
        return self.config_dir / "llama-swap.pending.yaml"

    @property
    def auth_yaml(self) -> Path:
        return self.config_dir / "auth.yaml"

    @property
    def secrets_env(self) -> Path:
        return self.config_dir / "secrets.env"

    @property
    def bench_profiles_dir(self) -> Path:
        return self.config_dir / "bench_profiles"

    @property
    def plugins_dir(self) -> Path:
        return self.config_dir / "plugins"

    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def bin_pkg_dir(self) -> Path:
        return self.data_dir / "bin" / "pkg"

    @property
    def python_dir(self) -> Path:
        return self.data_dir / "python"

    @property
    def venvs_dir(self) -> Path:
        return self.data_dir / "venvs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def templates_dir(self) -> Path:
        return self.data_dir / "templates"

    @property
    def loras_dir(self) -> Path:
        return self.data_dir / "loras"

    @property
    def db_dir(self) -> Path:
        return self.data_dir / "db"

    @property
    def db_path(self) -> Path:
        return self.db_dir / "chassis.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def uv_cache_dir(self) -> Path:
        return self.cache_dir / "uv"

    @property
    def hf_cache_dir(self) -> Path:
        return self.cache_dir / "hf"

    @property
    def prompt_cache_dir(self) -> Path:
        return self.cache_dir / "prompts"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "r"

    def all_directories(self) -> list[Path]:
        return [
            self.root,
            self.config_dir,
            self.slots_dir,
            self.bench_profiles_dir,
            self.plugins_dir,
            self.data_dir,
            self.bin_pkg_dir,
            self.python_dir,
            self.venvs_dir,
            self.models_dir,
            self.templates_dir,
            self.loras_dir,
            self.db_dir,
            self.cache_dir,
            self.uv_cache_dir,
            self.hf_cache_dir,
            self.prompt_cache_dir,
            self.logs_dir,
            self.runtime_dir,
        ]

    def ensure_layout(self) -> None:
        """Create all required CHASSIS_HOME directories idempotently."""
        for directory in self.all_directories():
            directory.mkdir(parents=True, exist_ok=True)

    def uv_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return an environment dict that confines uv Python installs and caches inside CHASSIS_HOME."""
        env = dict(os.environ if base_env is None else base_env)
        env["UV_PYTHON_INSTALL_DIR"] = str(self.python_dir)
        env["UV_CACHE_DIR"] = str(self.uv_cache_dir)
        env["CHASSIS_HOME"] = str(self.root)
        return env

    def resolve_component_binary(
        self,
        lock: UpstreamLock,
        component: str,
        version: str | None = None,
    ) -> Path:
        """Resolve an installed binary directly from upstream.lock.json without OS symlinks.

        Supports explicit `local_binary` overrides (e.g., custom local builds) when no specific
        version override is requested; lockfile-managed versions remain strictly confined inside
        `data/bin/pkg/`.
        """
        comp = lock.components.get(component)
        if comp is None:
            raise WorkspaceError(f"Component '{component}' not found in upstream.lock.json")

        if version is None and comp.local_binary:
            local_path = Path(comp.local_binary).expanduser().resolve()
            if not local_path.is_file():
                raise WorkspaceError(
                    f"Configured local_binary for '{component}' does not exist: {local_path}"
                )
            return local_path

        target_version = version or comp.active_version
        if not target_version:
            raise WorkspaceError(f"Component '{component}' has no active version")
        ver_info = comp.versions.get(target_version)
        if ver_info is None:
            raise WorkspaceError(
                f"Version '{target_version}' not found for component '{component}'"
            )

        candidate = (self.root / ver_info.install_dir / ver_info.binary_relpath).resolve()
        pkg_root = self.bin_pkg_dir.resolve()
        try:
            candidate.relative_to(pkg_root)
        except ValueError as exc:
            raise WorkspaceError(
                f"Resolved binary path {candidate} escapes confined bin/pkg directory {pkg_root}"
            ) from exc
        return candidate
