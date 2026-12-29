"""Idempotent v1 -> v2 workspace migration (slots.d / legacy roles / settings)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json, atomic_write_yaml, read_json, read_yaml
from chassis.core.models import ApiRole, RolesConfig, default_api_roles
from chassis.core.workspace import Workspace


@dataclass
class MigrationReport:
    migrated_configs: list[str] = field(default_factory=list)
    migrated_roles: list[str] = field(default_factory=list)
    slots_archived: bool = False
    roles_migrated: bool = False
    settings_updated: bool = False
    journal_updated: bool = False

    @property
    def configs_migrated(self) -> int:
        return len(self.migrated_configs)

    @property
    def changed(self) -> bool:
        return bool(
            self.migrated_configs
            or self.migrated_roles
            or self.slots_archived
            or self.roles_migrated
            or self.settings_updated
            or self.journal_updated
        )


def _archive_dir(workspace: Workspace) -> Path:
    return workspace.config_dir / ".migrated_v1"


def _migrate_slots(workspace: Workspace, report: MigrationReport) -> dict[str, str]:
    """Migrate slots.d/*.yaml -> configs.d/*.yaml. Returns config_id -> original role_id."""
    slots_dir = workspace.config_dir / "slots.d"
    config_role_ids: dict[str, str] = {}
    if not slots_dir.is_dir():
        return config_role_ids
    workspace.configs_dir.mkdir(parents=True, exist_ok=True)
    for yaml_file in sorted(slots_dir.glob("*.yaml")):
        try:
            raw = read_yaml(yaml_file)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        config_id = str(raw.pop("slot_id", yaml_file.stem))
        role_id = raw.pop("role_id", None)
        if role_id:
            config_role_ids[config_id] = str(role_id)
        raw["config_id"] = config_id
        raw["schema_version"] = 2
        raw.pop("virtual_aliases", None)
        raw.setdefault("expose_in_api", False)
        tags = list(raw.get("tags") or [])
        if role_id and str(role_id) not in tags:
            tags.append(str(role_id))
        raw["tags"] = tags
        placement = raw.get("placement") if isinstance(raw.get("placement"), dict) else {}
        if raw.get("status") == "ready" and not placement.get("calibrated_capacities_mib"):
            raw["status"] = "uncalibrated"
        atomic_write_yaml(workspace.configs_dir / f"{config_id}.yaml", raw)
        report.migrated_configs.append(config_id)
    # Archive legacy slots.d non-destructively.
    dest = _archive_dir(workspace) / "slots.d"
    if dest.exists():
        for src_file in sorted(slots_dir.glob("*.yaml")):
            shutil.copy2(src_file, dest / src_file.name)
        shutil.rmtree(slots_dir)
    else:
        slots_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(slots_dir), str(dest))
    report.slots_archived = True
    return config_role_ids


def _is_v2_roles(raw: Any) -> bool:
    return isinstance(raw, dict) and raw.get("schema_version") == 2 and isinstance(raw.get("roles"), list)


def _migrate_roles(
    workspace: Workspace,
    report: MigrationReport,
    config_role_ids: dict[str, str],
    *,
    reconcile_role_aliases: dict[str, str] | None,
    settings_raw: dict[str, Any] | None,
) -> None:
    roles_path = workspace.roles_yaml
    legacy_raw: dict[str, Any] | None = None
    if roles_path.is_file():
        try:
            loaded = read_yaml(roles_path)
        except Exception:
            loaded = None
        if isinstance(loaded, dict) and not _is_v2_roles(loaded):
            legacy_raw = loaded
    metadata: dict[str, dict[str, Any]] = {}
    if settings_raw:
        for entry in settings_raw.get("role_definitions") or []:
            if isinstance(entry, dict) and entry.get("id"):
                metadata[str(entry["id"])] = entry
    if legacy_raw is None and not metadata:
        return

    pins: dict[str, str] = {}
    if legacy_raw is not None:
        modes = legacy_raw.get("modes") if isinstance(legacy_raw.get("modes"), dict) else {}
        active = str(legacy_raw.get("active_mode") or "daily_driver")
        mode = modes.get(active) if isinstance(modes.get(active), dict) else None
        if mode is None and modes:
            # Fall back to the first mode if the named active mode is absent.
            mode = next((m for m in modes.values() if isinstance(m, dict)), None)
        if mode and isinstance(mode.get("roles"), dict):
            pins = {str(k): str(v) for k, v in mode["roles"].items()}

    aliases = dict(reconcile_role_aliases or {})
    canonical_pins: dict[str, str] = {}
    for legacy_id, config_id in pins.items():
        canonical = aliases.get(legacy_id)
        if canonical is None and config_role_ids.get(config_id) and config_role_ids[config_id] != legacy_id:
            canonical = config_role_ids[config_id]
        canonical_pins[canonical or legacy_id] = config_id

    def _make(role_id: str, config_id: str | None) -> ApiRole:
        meta = metadata.get(role_id, {})
        return ApiRole(
            id=role_id,
            label=str(meta.get("label") or role_id.replace("_", " ").replace("-", " ").title()),
            color=str(meta.get("color") or "#60a5fa"),
            desc=str(meta.get("desc") or ""),
            config_id=config_id,
        )

    roles: list[ApiRole] = []
    seen: set[str] = set()
    for starter in default_api_roles():
        meta = metadata.get(starter.id, {})
        role = ApiRole(
            id=starter.id,
            label=str(meta.get("label") or starter.label),
            color=str(meta.get("color") or starter.color),
            desc=str(meta.get("desc") or starter.desc),
            config_id=canonical_pins.get(starter.id),
        )
        roles.append(role)
        seen.add(starter.id)
    for role_id, config_id in canonical_pins.items():
        if role_id in seen:
            continue
        meta = metadata.get(role_id, {})
        if meta.get("api_exposed") is False:
            continue
        roles.append(_make(role_id, config_id))
        seen.add(role_id)
    # Roles present only in metadata are not created (only starters + pinned roles).

    if legacy_raw is not None:
        archive = _archive_dir(workspace)
        archive.mkdir(parents=True, exist_ok=True)
        shutil.copy2(roles_path, archive / "roles.yaml")
    atomic_write_yaml(roles_path, RolesConfig(roles=roles).model_dump(mode="json"))
    report.roles_migrated = True
    report.migrated_roles = [r.id for r in roles]


def _migrate_settings(workspace: Workspace, report: MigrationReport) -> dict[str, Any] | None:
    path = workspace.settings_json
    if not path.is_file():
        return None
    try:
        raw = read_json(path)
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    original = dict(raw)
    if "role_definitions" in raw:
        raw.pop("role_definitions")
        atomic_write_json(path, raw)
        report.settings_updated = True
    return original


def _migrate_journal(workspace: Workspace, report: MigrationReport) -> None:
    path = workspace.recovery_journal_json
    if not path.is_file():
        return
    try:
        raw = read_json(path)
    except Exception:
        return
    if not isinstance(raw, dict):
        return
    changed = False
    if "paused_slots" in raw:
        paused = list(raw.pop("paused_slots") or [])
        existing = list(raw.get("paused_configs") or [])
        raw["paused_configs"] = list(dict.fromkeys([*existing, *paused]))
        changed = True
    leases = raw.get("active_leases")
    if isinstance(leases, dict):
        for lease in leases.values():
            if isinstance(lease, dict) and "target_slot_id" in lease:
                lease["target_config_id"] = lease.pop("target_slot_id")
                changed = True
    if changed:
        atomic_write_json(path, raw)
        report.journal_updated = True


def migrate_workspace_v2(
    workspace: Workspace,
    *,
    reconcile_role_aliases: dict[str, str] | None = None,
) -> MigrationReport:
    report = MigrationReport()
    config_role_ids = _migrate_slots(workspace, report)
    settings_raw = _migrate_settings(workspace, report)
    _migrate_roles(
        workspace,
        report,
        config_role_ids,
        reconcile_role_aliases=reconcile_role_aliases,
        settings_raw=settings_raw,
    )
    _migrate_journal(workspace, report)
    return report
