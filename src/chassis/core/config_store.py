"""Atomic YAML/JSON persistence helpers and typed ConfigStore."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from chassis.core.models import (
    HardwareProfile,
    ModelFamiliesConfig,
    RolesConfig,
    RunConfig,
    SettingsConfig,
    UpstreamLock,
)
from chassis.core.paths import safe_resolve_under
from chassis.core.workspace import Workspace

logger = logging.getLogger(__name__)

_REPLACE_MAX_RETRIES = 6
_REPLACE_BACKOFF_BASE_S = 0.02


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int | None = None,
) -> None:
    """Atomically write text via sibling temp file, fsync, and os.replace with lock retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_path = path.parent / tmp_name

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    create_mode = mode if mode is not None else 0o644

    fd = -1
    try:
        fd = os.open(tmp_path, flags, create_mode)
        if mode is not None and os.name == "posix":
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1  # Ownership transferred to file object
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())

        last_err: OSError | None = None
        for attempt in range(_REPLACE_MAX_RETRIES):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except (PermissionError, OSError) as exc:
                last_err = exc
                if attempt + 1 < _REPLACE_MAX_RETRIES:
                    time.sleep(_REPLACE_BACKOFF_BASE_S * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if fd != -1:
            os.close(fd)
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def atomic_write_json(path: Path, data: Any, *, mode: int | None = None) -> None:
    text = json.dumps(data, indent=2, sort_keys=False) + "\n"
    atomic_write_text(path, text, mode=mode)


def atomic_write_yaml(path: Path, data: Any, *, mode: int | None = None) -> None:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    atomic_write_text(path, text, mode=mode)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path: Path) -> Any:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {} if loaded is None else loaded


class ConfigStore:
    """Typed atomic store for CHASSIS_HOME/config/* files."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.corrupt_configs: dict[str, str] = {}
        self._settings_cache_key: tuple[int, int] | None = None
        self._settings_cache_val: SettingsConfig | None = None

    # Hardware profile
    def load_hardware(self) -> HardwareProfile | None:
        path = self.workspace.hardware_json
        if not path.exists():
            return None
        return HardwareProfile.model_validate(read_json(path))

    def save_hardware(self, profile: HardwareProfile) -> None:
        atomic_write_json(self.workspace.hardware_json, profile.model_dump(mode="json"))

    # Settings
    def load_settings(self) -> SettingsConfig:
        path = self.workspace.settings_json
        try:
            st = path.stat()
        except OSError:
            self._settings_cache_key = None
            self._settings_cache_val = None
            return SettingsConfig()
        key = (st.st_mtime_ns, st.st_size)
        if self._settings_cache_key == key and self._settings_cache_val is not None:
            return self._settings_cache_val.model_copy(deep=True)
        parsed = SettingsConfig.model_validate(read_json(path))
        self._settings_cache_key = key
        self._settings_cache_val = parsed
        return parsed.model_copy(deep=True)

    def save_settings(self, settings: SettingsConfig) -> None:
        atomic_write_json(self.workspace.settings_json, settings.model_dump(mode="json"))
        self._settings_cache_key = None
        self._settings_cache_val = None

    # Configs (config/configs.d/<config_id>.yaml)
    def config_path(self, config_id: str) -> Path:
        safe_id = config_id.strip()
        if not safe_id or "/" in safe_id or "\\" in safe_id or ".." in safe_id or "\x00" in safe_id:
            raise ValueError(f"Invalid config_id: {config_id!r}")
        return safe_resolve_under(self.workspace.configs_dir, f"{safe_id}.yaml", allow_self=False)

    def list_configs(self) -> list[RunConfig]:
        self.corrupt_configs = {}
        configs_dir = self.workspace.configs_dir
        if not configs_dir.exists():
            return []
        configs: list[RunConfig] = []
        for yaml_file in sorted(configs_dir.glob("*.yaml")):
            try:
                configs.append(RunConfig.model_validate(read_yaml(yaml_file)))
            except (ValidationError, yaml.YAMLError, OSError) as exc:
                self.corrupt_configs[yaml_file.name] = str(exc)
                logger.warning(
                    "Skipping corrupt config file",
                    extra={"config_file": yaml_file.name, "error": str(exc)},
                )
        return configs

    def load_config(self, config_id: str) -> RunConfig | None:
        path = self.config_path(config_id)
        if not path.exists():
            return None
        return RunConfig.model_validate(read_yaml(path))

    def save_config(self, config: RunConfig) -> Path:
        path = self.config_path(config.config_id)
        atomic_write_yaml(path, config.model_dump(mode="json"))
        return path

    def delete_config(self, config_id: str) -> bool:
        path = self.config_path(config_id)
        if path.exists():
            path.unlink()
            return True
        return False

    # API Roles
    def load_roles(self) -> RolesConfig:
        path = self.workspace.roles_yaml
        if not path.exists():
            return RolesConfig()
        return RolesConfig.model_validate(read_yaml(path))

    def save_roles(self, roles: RolesConfig) -> None:
        atomic_write_yaml(self.workspace.roles_yaml, roles.model_dump(mode="json"))

    # Upstream Lockfile
    def load_upstream_lock(self) -> UpstreamLock:
        path = self.workspace.upstream_lock_json
        if not path.exists():
            return UpstreamLock()
        return UpstreamLock.model_validate(read_json(path))

    def save_upstream_lock(self, lock: UpstreamLock) -> None:
        atomic_write_json(self.workspace.upstream_lock_json, lock.model_dump(mode="json"))

    # Model Families (lightweight zero-copy grouping metadata)
    def load_model_families(self) -> ModelFamiliesConfig:
        path = self.workspace.model_families_json
        if not path.exists():
            return ModelFamiliesConfig()
        return ModelFamiliesConfig.model_validate(read_json(path))

    def save_model_families(self, families: ModelFamiliesConfig) -> None:
        atomic_write_json(self.workspace.model_families_json, families.model_dump(mode="json"))


def ensure_role_tag_on_config(
    store: ConfigStore,
    role_id: str,
    config_id: str | None,
) -> bool:
    """Ensure ``role_id`` is present in ``config.tags`` when pinned to ``config_id``.

    Existing tags are never removed when a role is later unpinned or swapped so
    previously pinned configs remain easy to track as candidates for that role.
    Returns True if the config file was modified and saved.
    """
    if not config_id:
        return False
    tag = role_id.strip()
    if not tag:
        return False
    config = store.load_config(config_id)
    if config is None or tag.strip().lower() in {t.lower() for t in config.tags}:
        return False
    config.tags.append(tag)
    store.save_config(config)
    return True
