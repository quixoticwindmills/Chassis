"""CLI commands for viewing and managing tags across API Roles, Model Families, and Configs."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from chassis.cli.common import _emit, _print_table
from chassis.core.config_store import ConfigStore
from chassis.core.models import ModelFamilyRecord
from chassis.core.workspace import Workspace
from chassis.daemon.routes.system import resolve_families_with_artifacts
from chassis.library.artifacts import ArtifactRegistry

tag_app = typer.Typer(
    help="View and manage tags across API Roles, Model Families, and Configs.",
    no_args_is_help=True,
)


def _normalize_tags(raw_tags: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_tags:
        tag = raw.strip()
        if tag and tag.lower() not in seen:
            seen.add(tag.lower())
            result.append(tag)
    return result


def _validate_target(config_id: str | None, family_id: str | None, as_json: bool) -> None:
    if bool(config_id) == bool(family_id):
        msg = "Specify exactly one of --config <config_id> or --family <family_id>"
        _emit({"error": msg}, as_json, msg)
        raise typer.Exit(code=1)


def _update_family_tags_cli(
    ws: Workspace,
    store: ConfigStore,
    family_id: str,
    new_tags: list[str],
    *,
    sync_existing: bool,
) -> tuple[list[str], list[str]]:
    saved = store.load_model_families()
    artifacts = ArtifactRegistry(ws, store).list_artifacts()
    resolved = resolve_families_with_artifacts(saved, artifacts)
    resolved_fam = next((f for f in resolved if f["family_id"] == family_id), None)
    target = next((f for f in saved.families if f.family_id == family_id), None)

    if target is None:
        if resolved_fam is None:
            raise ValueError(f"Model family {family_id!r} not found")
        target = ModelFamilyRecord(
            family_id=family_id,
            name=resolved_fam["name"],
            origin=resolved_fam.get("origin", ""),
            hf_repo=resolved_fam.get("hf_repo"),
            arch=resolved_fam.get("arch"),
            artifact_ids=list(resolved_fam.get("artifact_ids", [])),
        )
        saved.families.append(target)

    old_tags = list(target.default_tags)
    old_lower = {t.lower() for t in old_tags}
    normalized = _normalize_tags(new_tags)
    new_lower = {t.lower() for t in normalized}

    added = [t for t in normalized if t.lower() not in old_lower]
    removed_lower = {t.lower() for t in old_tags if t.lower() not in new_lower}

    target.default_tags = normalized
    store.save_model_families(saved)

    updated_config_ids: list[str] = []
    if sync_existing and (added or removed_lower):
        family_artifact_ids = set(target.artifact_ids)
        if resolved_fam:
            family_artifact_ids.update(resolved_fam.get("artifact_ids", []))
        for cfg in store.list_configs():
            if cfg.artifact_id not in family_artifact_ids:
                continue
            next_tags = [t for t in cfg.tags if t.lower() not in removed_lower]
            existing_lower = {t.lower() for t in next_tags}
            for tag in added:
                if tag.lower() not in existing_lower:
                    next_tags.append(tag)
                    existing_lower.add(tag.lower())
            if next_tags != cfg.tags:
                cfg.tags = next_tags
                store.save_config(cfg)
                updated_config_ids.append(cfg.config_id)

    return normalized, updated_config_ids


@tag_app.command("list")
def tag_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List all existing tags across API Roles, Model Families, and Configs."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    roles = store.load_roles().roles
    families = store.load_model_families().families
    configs = store.list_configs()

    index: dict[str, dict[str, Any]] = {}

    def _entry(tag: str) -> dict[str, Any]:
        key = tag.lower()
        if key not in index:
            index[key] = {
                "tag": tag,
                "is_role": False,
                "families": [],
                "configs": [],
            }
        return index[key]

    for role in roles:
        e = _entry(role.id)
        e["is_role"] = True

    for fam in families:
        for tag in fam.default_tags:
            e = _entry(tag)
            if fam.family_id not in e["families"]:
                e["families"].append(fam.family_id)

    for cfg in configs:
        for tag in cfg.tags:
            e = _entry(tag)
            if cfg.config_id not in e["configs"]:
                e["configs"].append(cfg.config_id)

    items = sorted(index.values(), key=lambda x: (not x["is_role"], x["tag"].lower()))
    if as_json:
        _emit({"tags": items, "count": len(items)}, True)
        return
    if not items:
        typer.echo("No tags defined yet.")
        return
    rows = [
        [
            item["tag"],
            "role" if item["is_role"] else "custom",
            str(len(item["families"])),
            str(len(item["configs"])),
            ", ".join(item["configs"]) if item["configs"] else "-",
        ]
        for item in items
    ]
    _print_table(["TAG", "KIND", "FAMILIES", "CONFIGS", "USED BY CONFIGS"], rows)


@tag_app.command("add")
def tag_add(
    tag: Annotated[str, typer.Argument(help="Tag name to add.")],
    config: Annotated[str | None, typer.Option("--config", help="Target config_id.")] = None,
    family: Annotated[str | None, typer.Option("--family", help="Target family_id (syncs to family configs by default).")] = None,
    sync: Annotated[bool, typer.Option("--sync/--no-sync", help="When targeting --family, sync to existing configs.")] = True,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Add a tag to a Config or Model Family."""
    _validate_target(config, family, as_json)
    cleaned = tag.strip()
    if not cleaned:
        _emit({"error": "Tag cannot be empty"}, as_json, "Tag cannot be empty")
        raise typer.Exit(code=1)

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)

    if config:
        cfg = store.load_config(config)
        if cfg is None:
            _emit({"error": f"Config {config!r} not found"}, as_json, f"Config {config!r} not found")
            raise typer.Exit(code=1)
        cfg.tags = _normalize_tags([*cfg.tags, cleaned])
        store.save_config(cfg)
        _emit(
            {"target": "config", "config_id": config, "tags": cfg.tags},
            as_json,
            f"Config {config} tags: {', '.join(cfg.tags)}",
        )
        return

    assert family is not None
    saved = store.load_model_families()
    existing_fam = next((f for f in saved.families if f.family_id == family), None)
    base_tags = list(existing_fam.default_tags) if existing_fam else []
    try:
        tags_out, updated = _update_family_tags_cli(
            ws, store, family, [*base_tags, cleaned], sync_existing=sync
        )
    except ValueError as exc:
        _emit({"error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    _emit(
        {"target": "family", "family_id": family, "tags": tags_out, "updated_config_ids": updated},
        as_json,
        f"Family {family} tags: {', '.join(tags_out)} (synced {len(updated)} config(s))",
    )


@tag_app.command("remove")
def tag_remove(
    tag: Annotated[str, typer.Argument(help="Tag name to remove.")],
    config: Annotated[str | None, typer.Option("--config", help="Target config_id.")] = None,
    family: Annotated[str | None, typer.Option("--family", help="Target family_id (syncs removal to family configs by default).")] = None,
    sync: Annotated[bool, typer.Option("--sync/--no-sync", help="When targeting --family, sync removal to existing configs.")] = True,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Remove a tag from a Config or Model Family."""
    _validate_target(config, family, as_json)
    cleaned = tag.strip().lower()
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)

    if config:
        cfg = store.load_config(config)
        if cfg is None:
            _emit({"error": f"Config {config!r} not found"}, as_json, f"Config {config!r} not found")
            raise typer.Exit(code=1)
        cfg.tags = [t for t in cfg.tags if t.lower() != cleaned]
        store.save_config(cfg)
        _emit(
            {"target": "config", "config_id": config, "tags": cfg.tags},
            as_json,
            f"Config {config} tags: {', '.join(cfg.tags) if cfg.tags else '(none)'}",
        )
        return

    assert family is not None
    saved = store.load_model_families()
    existing_fam = next((f for f in saved.families if f.family_id == family), None)
    base_tags = list(existing_fam.default_tags) if existing_fam else []
    next_tags = [t for t in base_tags if t.lower() != cleaned]
    try:
        tags_out, updated = _update_family_tags_cli(
            ws, store, family, next_tags, sync_existing=sync
        )
    except ValueError as exc:
        _emit({"error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    _emit(
        {"target": "family", "family_id": family, "tags": tags_out, "updated_config_ids": updated},
        as_json,
        f"Family {family} tags: {', '.join(tags_out) if tags_out else '(none)'} (synced {len(updated)} config(s))",
    )


@tag_app.command("set")
def tag_set(
    tags: Annotated[list[str] | None, typer.Argument(help="Tags to set (omit with --clear to clear all tags).")] = None,
    config: Annotated[str | None, typer.Option("--config", help="Target config_id.")] = None,
    family: Annotated[str | None, typer.Option("--family", help="Target family_id.")] = None,
    clear: Annotated[bool, typer.Option("--clear", help="Clear all tags on the target.")] = False,
    sync: Annotated[bool, typer.Option("--sync/--no-sync", help="When targeting --family, sync changes to existing configs.")] = True,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Replace all tags on a Config or Model Family."""
    _validate_target(config, family, as_json)
    if clear and tags:
        _emit({"error": "Cannot pass both tags and --clear"}, as_json, "Cannot pass both tags and --clear")
        raise typer.Exit(code=1)
    next_tags = [] if clear else _normalize_tags(list(tags or []))
    if not clear and not next_tags:
        _emit({"error": "Provide one or more tags, or pass --clear"}, as_json, "Provide one or more tags, or pass --clear")
        raise typer.Exit(code=1)

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)

    if config:
        cfg = store.load_config(config)
        if cfg is None:
            _emit({"error": f"Config {config!r} not found"}, as_json, f"Config {config!r} not found")
            raise typer.Exit(code=1)
        cfg.tags = next_tags
        store.save_config(cfg)
        _emit(
            {"target": "config", "config_id": config, "tags": cfg.tags},
            as_json,
            f"Config {config} tags: {', '.join(cfg.tags) if cfg.tags else '(none)'}",
        )
        return

    assert family is not None
    try:
        tags_out, updated = _update_family_tags_cli(
            ws, store, family, next_tags, sync_existing=sync
        )
    except ValueError as exc:
        _emit({"error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    _emit(
        {"target": "family", "family_id": family, "tags": tags_out, "updated_config_ids": updated},
        as_json,
        f"Family {family} tags: {', '.join(tags_out) if tags_out else '(none)'} (synced {len(updated)} config(s))",
    )
