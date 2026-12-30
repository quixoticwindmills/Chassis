"""Router, update, and plugin command groups."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote as _url_quote

import typer

from chassis.cli.common import _compile_and_promote_router, _emit
from chassis.core.config_store import ConfigStore
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.ecosystem.plugins import (
    PluginManager,
    build_comfyui_router_model_config,
    load_builtin_manifest,
)
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.updates.manager import UpdateManager

router_app = typer.Typer(help="Manage decoupled llama-swap router.", no_args_is_help=True)
update_app = typer.Typer(help="Stage, assess, promote, and roll back upstream engines and llama-swap.", no_args_is_help=True)
plugin_app = typer.Typer(help="Manage tab-based plugins (Chariot, Canary, ComfyUI, third-party).", no_args_is_help=True)

@update_app.command("status")
def update_status(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Show active and previous versions pinned in config/upstream.lock.json."""
    lock = ConfigStore(Workspace(chassis_home)).load_upstream_lock()
    typer.echo(json.dumps(lock.model_dump(mode="json"), indent=2))


@update_app.command("assess")
def update_assess(
    component: Annotated[str, typer.Argument(help="Component ID (e.g., llama-swap, llama.cpp:llamAmpere, strata:basalt)")],
    version: Annotated[str, typer.Option("--version", "-v")],
    source: Annotated[str, typer.Option("--source", help="Local archive/binary path or release URL")],
    binary_relpath: Annotated[str, typer.Option("--binary-relpath")],
    expected_sha256: Annotated[str | None, typer.Option("--sha256")] = None,
    config_id: Annotated[str | None, typer.Option("--config", "-c", help="Optional config for engine canary")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    import chassis.cli.main as _cli_main
    """Stage a candidate binary and run contract diffs + ephemeral canaries without touching live state."""
    from dataclasses import asdict

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reached, status_code, payload = _cli_main._try_daemon_request(
        ws,
        "POST",
        f"/api/v1/updates/{_url_quote(component, safe='')}/assess",
        json_body={
            "candidate_version": version,
            "source": source,
            "binary_relpath": binary_relpath,
            "expected_sha256": expected_sha256,
            "canary_config_id": config_id,
        },
        timeout=300.0,
    )
    if reached:
        if 200 <= status_code < 300:
            typer.echo(json.dumps(payload, indent=2))
            if isinstance(payload, dict) and payload.get("verdict") == "fail":
                raise typer.Exit(code=1)
            return
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        typer.echo(f"Daemon assessment error ({status_code}): {detail}", err=True)
        raise typer.Exit(code=1)

    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
    reg = build_registry(ws)

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=reg,
                router_lifecycle=RouterLifecycleManager(ws, store.load_settings()),
            )
            cfg = store.load_config(config_id) if config_id else None
            art = (
                ArtifactRegistry(ws, store, engine_registry=reg).get_artifact(cfg.artifact_id)
                if cfg
                else None
            )
            report = await mgr.assess(
                component=component,
                candidate_version=version,
                source=source,
                binary_relpath=binary_relpath,
                hw=hw,
                expected_sha256=expected_sha256,
                canary_config=cfg,
                canary_artifact=art,
            )
            return asdict(report)

    res = asyncio.run(_run())
    typer.echo(json.dumps(res, indent=2))
    if res["verdict"] == "fail":
        raise typer.Exit(code=1)


@update_app.command("promote")
def update_promote(
    component: Annotated[str, typer.Argument(help="Component ID to promote")],
    version: Annotated[str, typer.Option("--version", "-v")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    import chassis.cli.main as _cli_main
    """Atomically promote a staged version in upstream.lock.json (restarts llama-swap only if promoting llama-swap)."""
    ws = Workspace(chassis_home)
    reached, status_code, payload = _cli_main._try_daemon_request(
        ws,
        "POST",
        f"/api/v1/updates/{_url_quote(component, safe='')}/promote",
        json_body={"version": version},
        timeout=60.0,
    )
    if reached:
        if 200 <= status_code < 300:
            typer.echo(json.dumps(payload, indent=2))
            return
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        typer.echo(f"Daemon promote error ({status_code}): {detail}", err=True)
        raise typer.Exit(code=1)

    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=build_registry(ws),
                router_lifecycle=RouterLifecycleManager(ws, store.load_settings()),
            )
            return await mgr.promote(component=component, version=version, hw=hw)

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@update_app.command("rollback")
def update_rollback(
    component: Annotated[str, typer.Argument(help="Component ID to roll back to previous_version")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    import chassis.cli.main as _cli_main
    """Atomically revert a component to its pinned previous_version."""
    ws = Workspace(chassis_home)
    reached, status_code, payload = _cli_main._try_daemon_request(
        ws,
        "POST",
        f"/api/v1/updates/{_url_quote(component, safe='')}/rollback",
        timeout=60.0,
    )
    if reached:
        if 200 <= status_code < 300:
            typer.echo(json.dumps(payload, indent=2))
            return
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        typer.echo(f"Daemon rollback error ({status_code}): {detail}", err=True)
        raise typer.Exit(code=1)

    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=build_registry(ws),
                router_lifecycle=RouterLifecycleManager(ws, store.load_settings()),
            )
            return await mgr.rollback(component=component, hw=hw)

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@plugin_app.command("list")
def plugin_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """List installed plugin manifests."""
    mgr = PluginManager(Workspace(chassis_home), {})
    loaded = mgr.load_all()
    typer.echo(json.dumps([p.ui_descriptor() for p in loaded], indent=2))


@plugin_app.command("enable-builtin")
def plugin_enable_builtin(
    plugin_id: Annotated[str, typer.Argument(help="Built-in plugin ID: chariot | canary | comfyui")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Install a built-in reference plugin manifest into CHASSIS_HOME/config/plugins/."""
    manifest = load_builtin_manifest(plugin_id)
    mgr = PluginManager(Workspace(chassis_home), {})
    loaded = mgr.register_manifest(manifest, persist=True)
    typer.echo(json.dumps(loaded.ui_descriptor(), indent=2))


@plugin_app.command("comfyui-config")
def plugin_comfyui_config(
    cmd: Annotated[str, typer.Option("--cmd")] = "python main.py --listen 127.0.0.1 --port ${PORT}",
    gpu_pool: Annotated[str, typer.Option("--gpu-pool")] = "gpu0",
    vram_mib: Annotated[int, typer.Option("--vram-mib")] = 12288,
) -> None:
    """Print the llama-swap comfyui_auto pool registration snippet."""
    cfg = build_comfyui_router_model_config(comfyui_cmd=cmd, gpu_pool=gpu_pool, vram_mib=vram_mib)
    typer.echo(json.dumps(cfg, indent=2))


@router_app.command("status")
def router_status(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    info = RouterLifecycleManager(ws, ConfigStore(ws).load_settings()).status()
    _emit({"running": info.running, "pid": info.pid, "mode": info.mode, "listen_addr": info.listen_addr, "config_path": info.config_path, "binary_path": info.binary_path}, as_json, "Router running" if info.running else "Router not running")
    if not info.running:
        raise typer.Exit(code=1)

@router_app.command("stop")
def router_stop(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    stopped = RouterLifecycleManager(ws, ConfigStore(ws).load_settings()).stop()
    _emit({"stopped": stopped, "running": False}, as_json, "Router stopped" if stopped else "Router not running")

@router_app.command("start")
def router_start(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import shutil as _sh

    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    warnings: list[str] = []
    binary = None
    with contextlib.suppress(Exception):
        binary = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
    if (binary is None or not binary.is_file()) and allow_system_llama_swap:
        w = _sh.which("llama-swap")
        if w:
            binary = Path(w)
            warnings.append(f"Using external system llama-swap on PATH: {binary} (--allow-system-llama-swap)")
    if binary is None or not binary.is_file():
        payload: dict[str, Any] = {"running": False, "error": "llama-swap not provisioned in upstream.lock.json; run 'chassis engine install llama-swap' (or pass --allow-system-llama-swap)"}
        if warnings:
            payload["warnings"] = warnings
        _emit(payload, as_json, payload["error"])
        raise typer.Exit(code=1)
    if not ws.llama_swap_yaml.exists():
        try:
            from chassis.core.config_store import atomic_write_text
            from chassis.router.compiler import compile_llama_swap_config
            hw = store.load_hardware() or _cli_main.probe_hardware(settings)
            compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=store.list_configs(), roles=store.load_roles(), settings=settings)
            atomic_write_text(ws.llama_swap_yaml, compiled.yaml_text)
        except Exception:
            pass
    info = RouterLifecycleManager(ws, settings).ensure_running(binary)
    payload = {"running": info.running, "pid": info.pid, "mode": info.mode, "listen_addr": info.listen_addr, "config_path": info.config_path, "binary_path": info.binary_path}
    if warnings:
        payload["warnings"] = warnings
    _emit(payload, as_json, "Router started")
    if not info.running:
        raise typer.Exit(code=1)

@router_app.command("apply")
def router_apply(allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    validated = False
    err = None
    warnings: list[str] = []
    try:
        validated, err, warnings = _compile_and_promote_router(ws, store, store.load_settings(), allow_system_llama_swap=allow_system_llama_swap)
    except Exception as exc:
        err = str(exc)
    _emit({"applied": validated, "validated": validated, "error": err, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, "Router config applied" if validated else f"Router config apply failed: {err}")
    if not validated:
        raise typer.Exit(code=1)

@router_app.command("restart")
def router_restart(allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import shutil as _sh

    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    RouterLifecycleManager(ws, settings).stop()
    warnings: list[str] = []
    binary = None
    with contextlib.suppress(Exception):
        binary = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
    if (binary is None or not binary.is_file()) and allow_system_llama_swap:
        w = _sh.which("llama-swap")
        if w:
            binary = Path(w)
            warnings.append(f"Using external system llama-swap on PATH: {binary} (--allow-system-llama-swap)")
    if binary is None or not binary.is_file():
        payload: dict[str, Any] = {"running": False, "error": "llama-swap not provisioned in upstream.lock.json; run 'chassis engine install llama-swap' (or pass --allow-system-llama-swap)"}
        if warnings:
            payload["warnings"] = warnings
        _emit(payload, as_json, payload["error"])
        raise typer.Exit(code=1)
    if not ws.llama_swap_yaml.exists():
        try:
            from chassis.core.config_store import atomic_write_text
            from chassis.router.compiler import compile_llama_swap_config
            hw = store.load_hardware() or _cli_main.probe_hardware(settings)
            compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=store.list_configs(), roles=store.load_roles(), settings=settings)
            atomic_write_text(ws.llama_swap_yaml, compiled.yaml_text)
        except Exception:
            pass
    info = RouterLifecycleManager(ws, settings).ensure_running(binary)
    payload = {"running": info.running, "pid": info.pid, "mode": info.mode, "listen_addr": info.listen_addr, "config_path": info.config_path, "binary_path": info.binary_path}
    if warnings:
        payload["warnings"] = warnings
    _emit(payload, as_json, "Router restarted")
    if not info.running:
        raise typer.Exit(code=1)

