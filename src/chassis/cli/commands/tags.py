"""CLI commands for viewing and managing tags across API Roles, Model Families, and Configs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import typer

from chassis.cli.common import _emit, _print_table, _resolve_daemon_target
from chassis.core.config_store import ConfigStore
from chassis.core.models import normalize_tags
from chassis.core.workspace import Workspace
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.families import update_family_tags_in_store

tag_app = typer.Typer(
    help="View and manage tags across API Roles, Model Families, and Configs.",
    no_args_is_help=True,
)


def _validate_target(config_id: str | None, family_id: str | None, as_json: bool) -> None:
    if bool(config_id) == bool(family_id):
        msg = "Specify exactly one of --config <config_id> or --family <family_id>"
        _emit({"error": msg}, as_json, msg)
        raise typer.Exit(code=1)


def _mutate_config_tags(
    ws: Workspace,
    store: ConfigStore,
    config_id: str,
    mutator: Callable[[list[str]], list[str]],
    *,
    as_json: bool,
) -> dict[str, Any]:
    """Apply `mutator` to a config's tags via the live daemon when bound to `ws`, else local ConfigStore."""
    import chassis.cli.main as _cli_main

    reached_status, ws_matches = _resolve_daemon_target(ws, as_json=as_json)
    if reached_status and ws_matches is True:
        encoded = quote(config_id, safe="")
        reached_get, sc_get, cfg_body = _cli_main._try_daemon_request(ws, "GET", f"/api/v1/configs/{encoded}")
        if reached_get:
            if sc_get == 404:
                _emit({"error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
                raise typer.Exit(code=1)
            if not (200 <= sc_get < 300 and isinstance(cfg_body, dict)):
                detail = cfg_body.get("detail", cfg_body) if isinstance(cfg_body, dict) else cfg_body
                _emit(
                    {"error": f"Daemon config read failed ({sc_get}): {detail}"},
                    as_json,
                    f"Daemon config read failed ({sc_get}): {detail}",
                )
                raise typer.Exit(code=1)
            next_tags = normalize_tags(mutator(list(cfg_body.get("tags") or [])))
            updated_body = dict(cfg_body)
            updated_body["tags"] = next_tags
            reached_put, sc_put, put_body = _cli_main._try_daemon_request(
                ws, "PUT", f"/api/v1/configs/{encoded}", json_body=updated_body
            )
            if reached_put:
                if 200 <= sc_put < 300 and isinstance(put_body, dict):
                    return {
                        "target": "config",
                        "config_id": config_id,
                        "tags": list(put_body.get("tags", next_tags)),
                        "source": "daemon",
                    }
                detail = put_body.get("detail", put_body) if isinstance(put_body, dict) else put_body
                _emit(
                    {"error": f"Daemon config update failed ({sc_put}): {detail}"},
                    as_json,
                    f"Daemon config update failed ({sc_put}): {detail}",
                )
                raise typer.Exit(code=1)

    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    cfg.tags = normalize_tags(mutator(list(cfg.tags)))
    store.save_config(cfg)
    result: dict[str, Any] = {"target": "config", "config_id": config_id, "tags": cfg.tags, "source": "local"}
    if reached_status and ws_matches is False:
        result["daemon_skipped"] = "daemon is bound to a different workspace"
    return result


def _mutate_family_tags(
    ws: Workspace,
    store: ConfigStore,
    family_id: str,
    mutator: Callable[[list[str]], list[str]],
    *,
    needs_existing: bool,
    sync_existing: bool,
    as_json: bool,
) -> dict[str, Any]:
    """Apply `mutator` to a family's default tags via the live daemon when bound to `ws`, else local ConfigStore."""
    import chassis.cli.main as _cli_main

    reached_status, ws_matches = _resolve_daemon_target(ws, as_json=as_json)
    if reached_status and ws_matches is True:
        base_tags: list[str] = []
        daemon_ready = True
        if needs_existing:
            reached_fam, sc_fam, fam_body = _cli_main._try_daemon_request(ws, "GET", "/api/v1/families")
            if not reached_fam:
                daemon_ready = False
            elif 200 <= sc_fam < 300 and isinstance(fam_body, dict):
                fams = fam_body.get("families") if isinstance(fam_body.get("families"), list) else []
                matched = next((f for f in fams if isinstance(f, dict) and f.get("family_id") == family_id), None)
                if matched is None:
                    _emit({"error": f"Model family {family_id!r} not found"}, as_json, f"Model family {family_id!r} not found")
                    raise typer.Exit(code=1)
                base_tags = list(matched.get("default_tags") or [])
            else:
                detail = fam_body.get("detail", fam_body) if isinstance(fam_body, dict) else fam_body
                _emit(
                    {"error": f"Daemon families read failed ({sc_fam}): {detail}"},
                    as_json,
                    f"Daemon families read failed ({sc_fam}): {detail}",
                )
                raise typer.Exit(code=1)

        if daemon_ready:
            normalized = normalize_tags(mutator(base_tags))
            encoded = quote(family_id, safe="")
            reached_put, sc_put, put_body = _cli_main._try_daemon_request(
                ws,
                "PUT",
                f"/api/v1/families/{encoded}/tags",
                json_body={"tags": normalized, "sync_existing": sync_existing},
            )
            if reached_put:
                if 200 <= sc_put < 300 and isinstance(put_body, dict):
                    return {
                        "target": "family",
                        "family_id": family_id,
                        "tags": normalized,
                        "updated_config_ids": list(put_body.get("updated_config_ids", [])),
                        "source": "daemon",
                    }
                detail = put_body.get("detail", put_body) if isinstance(put_body, dict) else put_body
                _emit(
                    {"error": f"Daemon family tags update failed ({sc_put}): {detail}"},
                    as_json,
                    f"Daemon family tags update failed ({sc_put}): {detail}",
                )
                raise typer.Exit(code=1)

    saved = store.load_model_families()
    existing_fam = next((f for f in saved.families if f.family_id == family_id), None)
    local_base = list(existing_fam.default_tags) if existing_fam else []
    next_tags = normalize_tags(mutator(local_base))
    try:
        artifacts = ArtifactRegistry(ws, store).list_artifacts()
        _saved, tags_out, updated = update_family_tags_in_store(
            store, artifacts, family_id, next_tags, sync_existing=sync_existing
        )
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        _emit({"error": msg}, as_json, msg)
        raise typer.Exit(code=1) from exc
    result: dict[str, Any] = {
        "target": "family",
        "family_id": family_id,
        "tags": tags_out,
        "updated_config_ids": updated,
        "source": "local",
    }
    if reached_status and ws_matches is False:
        result["daemon_skipped"] = "daemon is bound to a different workspace"
    return result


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
        payload = _mutate_config_tags(ws, store, config, lambda cur: [*cur, cleaned], as_json=as_json)
        _emit(payload, as_json, f"Config {config} tags: {', '.join(payload['tags'])}")
        return

    assert family is not None
    payload = _mutate_family_tags(
        ws,
        store,
        family,
        lambda cur: [*cur, cleaned],
        needs_existing=True,
        sync_existing=sync,
        as_json=as_json,
    )
    _emit(
        payload,
        as_json,
        f"Family {family} tags: {', '.join(payload['tags'])} (synced {len(payload['updated_config_ids'])} config(s))",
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
    if not cleaned:
        _emit({"error": "Tag cannot be empty"}, as_json, "Tag cannot be empty")
        raise typer.Exit(code=1)
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)

    if config:
        payload = _mutate_config_tags(
            ws, store, config, lambda cur: [t for t in cur if t.lower() != cleaned], as_json=as_json
        )
        _emit(
            payload,
            as_json,
            f"Config {config} tags: {', '.join(payload['tags']) if payload['tags'] else '(none)'}",
        )
        return

    assert family is not None
    payload = _mutate_family_tags(
        ws,
        store,
        family,
        lambda cur: [t for t in cur if t.lower() != cleaned],
        needs_existing=True,
        sync_existing=sync,
        as_json=as_json,
    )
    _emit(
        payload,
        as_json,
        f"Family {family} tags: {', '.join(payload['tags']) if payload['tags'] else '(none)'} (synced {len(payload['updated_config_ids'])} config(s))",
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
    next_tags = [] if clear else normalize_tags(tags or [])
    if not clear and not next_tags:
        _emit({"error": "Provide one or more tags, or pass --clear"}, as_json, "Provide one or more tags, or pass --clear")
        raise typer.Exit(code=1)

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)

    if config:
        payload = _mutate_config_tags(ws, store, config, lambda _cur: next_tags, as_json=as_json)
        _emit(
            payload,
            as_json,
            f"Config {config} tags: {', '.join(payload['tags']) if payload['tags'] else '(none)'}",
        )
        return

    assert family is not None
    payload = _mutate_family_tags(
        ws,
        store,
        family,
        lambda _cur: next_tags,
        needs_existing=False,
        sync_existing=sync,
        as_json=as_json,
    )
    _emit(
        payload,
        as_json,
        f"Family {family} tags: {', '.join(payload['tags']) if payload['tags'] else '(none)'} (synced {len(payload['updated_config_ids'])} config(s))",
    )
