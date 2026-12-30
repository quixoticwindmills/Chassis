"""Thorough tests for idempotent v1 -> v2 workspace migration."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from chassis.core.config_store import ConfigStore, read_json, read_yaml
from chassis.core.migration import migrate_workspace_v2
from chassis.core.models import RolesConfig, RunConfig
from chassis.core.workspace import Workspace


def _write_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _slot_yaml(**over) -> dict:
    base = {
        "schema_version": 1,
        "slot_id": "muse-glimmer",
        "display_name": "Muse Glimmer",
        "enabled": True,
        "status": "ready",
        "artifact_id": "sha256:abc",
        "engine_component": "llama.cpp:glimmer-turbo",
        "role_id": "coding",
        "virtual_aliases": [{"alias_id": "muse:thinking", "strip_params": ["top_p"]}],
        "placement": {"gpus": [], "calibrated_capacities_mib": {}},
        "runtime": {"n_ctx": 8192},
    }
    base.update(over)
    return base


def _legacy_roles(**over) -> dict:
    base = {
        "active_mode": "daily_driver",
        "modes": {
            "daily_driver": {"label": "Daily", "roles": {"coder": "muse-glimmer", "chatting": "chat-config"}},
            "eval": {"label": "Eval", "roles": {"coder": "eval-config"}},
        },
    }
    base.update(over)
    return base


def _settings(**over) -> dict:
    base = {
        "daemon_port": 8420,
        "role_definitions": [
            {"id": "coding", "label": "Coding", "color": "#60a5fa", "desc": "Code gen", "api_exposed": True},
            {"id": "chatting", "label": "Chatting", "color": "#38bdf8", "desc": "Chat", "api_exposed": True},
            {"id": "experimental", "label": "Experimental", "color": "#f59e0b", "desc": "Exp", "api_exposed": False},
        ],
    }
    base.update(over)
    return base


def test_slot_to_config_conversion_and_archive(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.config_dir / "slots.d" / "muse-glimmer.yaml", _slot_yaml())
    report = migrate_workspace_v2(ws)
    assert report.migrated_configs == ["muse-glimmer"]
    assert report.slots_archived is True
    assert not (ws.config_dir / "slots.d").exists()
    archived = ws.config_dir / ".migrated_v1" / "slots.d" / "muse-glimmer.yaml"
    assert archived.exists()
    assert read_yaml(archived)["slot_id"] == "muse-glimmer"  # untouched backup

    raw = read_yaml(ws.configs_dir / "muse-glimmer.yaml")
    assert raw["config_id"] == "muse-glimmer" and "slot_id" not in raw
    assert raw["schema_version"] == 2
    assert "virtual_aliases" not in raw and "role_id" not in raw
    assert raw["tags"] == ["coding"]
    assert raw["expose_in_api"] is False
    assert raw["status"] == "uncalibrated"  # ready + empty calibrated_capacities_mib
    cfg = ConfigStore(ws).load_config("muse-glimmer")
    assert isinstance(cfg, RunConfig) and cfg.config_id == "muse-glimmer"


def test_slot_ready_with_calibration_stays_ready_and_expose_preserved(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.config_dir / "slots.d" / "cal.yaml", _slot_yaml(
        slot_id="cal", role_id=None, expose_in_api=True,
        placement={"gpus": [], "calibrated_capacities_mib": {"gpu0": 12000}}))
    _write_yaml(ws.config_dir / "slots.d" / "tagged.yaml", _slot_yaml(
        slot_id="tagged", role_id="coding", tags=["coding", "mine"], status="ready"))
    migrate_workspace_v2(ws)
    cal = read_yaml(ws.configs_dir / "cal.yaml")
    assert cal["status"] == "ready" and cal["expose_in_api"] is True and cal["tags"] == []
    tagged = read_yaml(ws.configs_dir / "tagged.yaml")
    assert tagged["tags"] == ["coding", "mine"]  # no duplicate


def test_slot_without_role_id_gets_empty_tags(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.config_dir / "slots.d" / "plain.yaml", _slot_yaml(slot_id="plain", role_id=None, status="uncalibrated"))
    migrate_workspace_v2(ws)
    raw = read_yaml(ws.configs_dir / "plain.yaml")
    assert raw["tags"] == [] and raw["status"] == "uncalibrated"


def test_legacy_roles_and_settings_to_flat_v2(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.config_dir / "slots.d" / "muse-glimmer.yaml", _slot_yaml())
    _write_yaml(ws.roles_yaml, _legacy_roles())
    _write_json(ws.settings_json, _settings())
    report = migrate_workspace_v2(ws)
    assert report.roles_migrated is True and report.settings_updated is True
    roles = ConfigStore(ws).load_roles()
    assert isinstance(roles, RolesConfig) and roles.schema_version == 2
    assert not hasattr(roles, "modes")
    by_id = {r.id: r for r in roles.roles}
    # coder -> coding via target config's role_id; chatting pin preserved
    assert by_id["coding"].config_id == "muse-glimmer"
    assert by_id["coding"].label == "Coding" and by_id["coding"].color == "#60a5fa"
    assert by_id["chatting"].config_id == "chat-config"
    assert "coder" not in by_id and "experimental" not in by_id
    assert read_yaml(ws.config_dir / ".migrated_v1" / "roles.yaml")["active_mode"] == "daily_driver"
    settings = read_json(ws.settings_json)
    assert "role_definitions" not in settings and settings["daemon_port"] == 8420


def test_explicit_reconcile_aliases(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.roles_yaml, _legacy_roles())
    _write_json(ws.settings_json, _settings())
    migrate_workspace_v2(ws, reconcile_role_aliases={"coder": "coding"})
    roles = ConfigStore(ws).load_roles()
    assert roles.get("coding").config_id == "muse-glimmer"
    assert roles.get("coder") is None


def test_unpinned_extra_role_from_metadata_only_not_created(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_json(ws.settings_json, _settings())
    report = migrate_workspace_v2(ws)
    assert report.roles_migrated is True
    roles = ConfigStore(ws).load_roles()
    assert {r.id for r in roles.roles} == {"chatting", "coding"}
    assert all(r.config_id is None for r in roles.roles)


def test_journal_paused_and_lease_targets(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_json(ws.recovery_journal_json, {
        "paused_slots": ["a", "b"], "paused_configs": ["b", "c"],
        "active_leases": {"l1": {"lease_id": "l1", "target_slot_id": "a"}, "l2": {"lease_id": "l2", "target_config_id": "x"}},
    })
    report = migrate_workspace_v2(ws)
    assert report.journal_updated is True
    raw = read_json(ws.recovery_journal_json)
    assert raw["paused_configs"] == ["b", "c", "a"] and "paused_slots" not in raw
    assert raw["active_leases"]["l1"]["target_config_id"] == "a"
    assert raw["active_leases"]["l2"]["target_config_id"] == "x"


def test_second_run_strictly_idempotent(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.config_dir / "slots.d" / "muse-glimmer.yaml", _slot_yaml())
    _write_yaml(ws.roles_yaml, _legacy_roles())
    _write_json(ws.settings_json, _settings())
    _write_json(ws.recovery_journal_json, {"paused_slots": ["muse-glimmer"], "active_leases": {"l": {"target_slot_id": "muse-glimmer"}}})
    first = migrate_workspace_v2(ws)
    assert first.changed is True
    snapshot = {str(p.relative_to(ws.root)): p.read_bytes() for p in sorted(ws.root.rglob("*")) if p.is_file()}
    second = migrate_workspace_v2(ws)
    assert second.changed is False
    assert second.migrated_configs == [] and second.migrated_roles == []
    assert second.slots_archived is False and second.roles_migrated is False
    assert second.settings_updated is False and second.journal_updated is False
    assert {str(p.relative_to(ws.root)): p.read_bytes() for p in sorted(ws.root.rglob("*")) if p.is_file()} == snapshot


def test_empty_and_already_v2_workspace_noop(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    assert migrate_workspace_v2(ws).changed is False
    store = ConfigStore(ws)
    store.save_config(RunConfig(config_id="c1", artifact_id="sha256:1", engine_component="llama.cpp:baseline"))
    store.save_roles(RolesConfig())
    assert migrate_workspace_v2(ws).changed is False


def test_active_mode_fallback_to_first_mode(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    _write_yaml(ws.roles_yaml, {"active_mode": "missing", "modes": {"only": {"roles": {"coding": "cfg-1"}}}})
    migrate_workspace_v2(ws)
    assert ConfigStore(ws).load_roles().get("coding").config_id == "cfg-1"
