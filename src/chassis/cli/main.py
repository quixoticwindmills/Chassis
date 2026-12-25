"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from chassis import __version__
from chassis.bench.matrix import (
    export_matrix_csv,
    export_matrix_jsonl,
    export_matrix_markdown,
    export_matrix_tsv,
    query_local_matrix_rows,
)
from chassis.cli.wizard.app import (
    ChassisWizardApp,
    run_non_interactive_wizard,
    run_plain_wizard,
    should_use_plain_mode,
)
from chassis.cli.wizard.state import WizardConfig, load_wizard_config_yaml
from chassis.cli.worker_cmds import register_worker_commands
from chassis.core.config_store import ConfigStore
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.db.engine import Database
from chassis.ecosystem.plugins import (
    PluginManager,
    build_comfyui_router_model_config,
    load_builtin_manifest,
)
from chassis.engines.registry import build_default_registry
from chassis.hardware.power import render_sudoers_snippet
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry, validate_template_dialect
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.updates.manager import UpdateManager

app = typer.Typer(
    name="chassis",
    help="Hardware-adaptive local LLM serving and optimization control plane.",
    no_args_is_help=True,
)
template_app = typer.Typer(help="Manage versioned .jinja chat templates.", no_args_is_help=True)
lora_app = typer.Typer(help="Manage typed GGUF/PEFT LoRA adapters.", no_args_is_help=True)
role_app = typer.Typer(help="Inspect and switch RoleAliases & Rig Operating Modes.", no_args_is_help=True)
bench_app = typer.Typer(help="Run pause-isolated benchmarks and export Performance Matrix sheets.", no_args_is_help=True)
power_app = typer.Typer(help="Inspect GPU power bounds and opt-in Linux power helper.", no_args_is_help=True)
update_app = typer.Typer(help="Stage, assess, promote, and roll back upstream engines and llama-swap.", no_args_is_help=True)
plugin_app = typer.Typer(help="Manage tab-based plugins (Chariot, Canary, ComfyUI, third-party).", no_args_is_help=True)

app.add_typer(template_app, name="template")
app.add_typer(lora_app, name="lora")
app.add_typer(role_app, name="role")
app.add_typer(bench_app, name="bench")
app.add_typer(power_app, name="power")
app.add_typer(update_app, name="update")
app.add_typer(plugin_app, name="plugin")


@app.callback()
def main() -> None:
    """Chassis CLI root."""


@app.command()
def version() -> None:
    """Print the Chassis version."""
    typer.echo(f"chassis {__version__}")


@app.command()
def init(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home", help="Target CHASSIS_HOME directory")] = None,
    no_anim: Annotated[bool, typer.Option("--no-anim", help="Disable terminal frame animations")] = False,
    plain: Annotated[bool, typer.Option("--plain", help="Plain text mode (auto-enabled on NO_COLOR or non-TTY)")] = False,
    non_interactive: Annotated[
        bool,
        typer.Option("--non-interactive", help="Run headless using --config YAML or defaults"),
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="YAML config file for headless init")] = None,
) -> None:
    """Run the guided hardware-adaptive Chassis setup wizard."""
    if non_interactive:
        summary = run_non_interactive_wizard(config, chassis_home=chassis_home)
        typer.echo(json.dumps(summary.model_dump(mode="json"), indent=2))
        return

    initial_cfg = load_wizard_config_yaml(config) if config is not None else WizardConfig()
    if chassis_home is not None:
        initial_cfg.chassis_home = str(chassis_home)

    if should_use_plain_mode(plain_flag=plain):
        _summary, text = run_plain_wizard(initial_cfg)
        typer.echo(text, nl=False)
        return

    wizard = ChassisWizardApp(
        initial_config=initial_cfg,
        no_anim=no_anim,
        download_starter=True,
        provision_local=True,
    )
    result = wizard.run()
    if result is not None:
        typer.echo(f"Chassis initialized at {result.chassis_home} ({result.gpu_count} GPU(s)).")


@app.command()
def gui(
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not launch system web browser")] = False,
) -> None:
    """Launch the Chassis control plane and open the lightweight Web SPA."""
    import webbrowser

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    settings = ConfigStore(ws).load_settings()
    bind_host = host or settings.daemon_host
    bind_port = port or settings.daemon_port
    url = f"http://{bind_host}:{bind_port}"
    typer.echo(f"Chassis Web UI listening at {url}")
    if not no_browser:
        webbrowser.open(url)
    fastapi_app = create_app(workspace=ws)
    uvicorn.run(fastapi_app, host=bind_host, port=bind_port, log_level="info")


@app.command()
def daemon(
    host: Annotated[str | None, typer.Option("--host", help="Bind host (defaults to settings.json)")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind port (defaults to settings.json)")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Run the Chassis FastAPI control-plane daemon."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    settings = ConfigStore(ws).load_settings()
    bind_host = host or settings.daemon_host
    bind_port = port or settings.daemon_port
    fastapi_app = create_app(workspace=ws)
    uvicorn.run(fastapi_app, host=bind_host, port=bind_port, log_level="info")


# ---------------------------------------------------------------------------
# `chassis template` subcommands
# ---------------------------------------------------------------------------


@template_app.command("list")
def template_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """List registered chat templates."""
    reg = ChatTemplateRegistry(Workspace(chassis_home))
    records = reg.list_templates()
    typer.echo(json.dumps([r.model_dump(mode="json") for r in records], indent=2))


@template_app.command("validate")
def template_validate(file_path: Annotated[Path, typer.Argument(help="Path to .jinja file")]) -> None:
    """Run pre-flight jinja2 + minja dialect validation on a .jinja file."""
    report = validate_template_dialect(file_path.read_text(encoding="utf-8"))
    typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
    if not report.jinja2_ok:
        raise typer.Exit(code=1)


@template_app.command("import")
def template_import(
    source: Annotated[str, typer.Argument(help="Local .jinja path or Hugging Face repo (owner/repo)")],
    template_id: Annotated[str | None, typer.Option("--id")] = None,
    filename: Annotated[str, typer.Option("--filename")] = "chat_template.jinja",
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Import and validate a chat template from a local file or Hugging Face repo."""
    ws = Workspace(chassis_home)
    reg = ChatTemplateRegistry(ws)
    path = Path(source).expanduser()
    if path.is_file():
        rec = reg.import_local(path, template_id=template_id)
    else:
        rec = asyncio.run(reg.import_from_hf(source, filename=filename, template_id=template_id))
    typer.echo(json.dumps(rec.model_dump(mode="json"), indent=2))


# ---------------------------------------------------------------------------
# `chassis lora` subcommands
# ---------------------------------------------------------------------------


@lora_app.command("list")
def lora_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """List registered typed LoRA adapters."""
    reg = LoraRegistry(Workspace(chassis_home))
    typer.echo(json.dumps([r.model_dump(mode="json") for r in reg.list_loras()], indent=2))


@lora_app.command("import")
def lora_import(
    source_path: Annotated[Path, typer.Argument(help="Path to .gguf LoRA file or PEFT directory")],
    lora_id: Annotated[str | None, typer.Option("--id")] = None,
    no_copy: Annotated[bool, typer.Option("--no-copy", help="Reference path without copying")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Import a GGUF or PEFT LoRA adapter and index its base architecture & rank."""
    reg = LoraRegistry(Workspace(chassis_home))
    rec = reg.import_local(source_path, lora_id=lora_id, copy_into_workspace=not no_copy)
    typer.echo(json.dumps(rec.model_dump(mode="json"), indent=2))


@lora_app.command("compatible")
def lora_compatible(
    artifact_id: Annotated[str, typer.Argument(help="Model artifact ID")],
    engine: Annotated[str, typer.Option("--engine")] = "llama.cpp:baseline",
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """List LoRAs compatible with the given model artifact and engine component."""
    ws = Workspace(chassis_home)
    art_reg = ArtifactRegistry(ws, ConfigStore(ws))
    art = art_reg.get_artifact(artifact_id)
    if art is None:
        typer.echo(f"Artifact {artifact_id!r} not found", err=True)
        raise typer.Exit(code=1)
    adapter = build_default_registry().get(engine)
    matches = LoraRegistry(ws).compatible_for(art, adapter)
    typer.echo(json.dumps([m.model_dump(mode="json") for m in matches], indent=2))


# ---------------------------------------------------------------------------
# `chassis role` subcommands
# ---------------------------------------------------------------------------


@role_app.command("list")
def role_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Show configured RoleAliases and Rig Operating Modes."""
    roles = ConfigStore(Workspace(chassis_home)).load_roles()
    typer.echo(json.dumps(roles.model_dump(mode="json"), indent=2))


@role_app.command("mode")
def role_mode(
    mode_id: Annotated[str, typer.Argument(help="Rig operating mode ID to activate")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Set the active Rig Operating Mode in config/roles.yaml."""
    store = ConfigStore(Workspace(chassis_home))
    roles = store.load_roles()
    if mode_id not in roles.modes:
        typer.echo(f"Mode {mode_id!r} not found in roles.yaml", err=True)
        raise typer.Exit(code=1)
    roles.active_mode = mode_id
    store.save_roles(roles)
    typer.echo(f"Active mode set to {mode_id}")


# ---------------------------------------------------------------------------
# `chassis bench` & `chassis power` subcommands
# ---------------------------------------------------------------------------


@bench_app.command("share")
def bench_share(
    fmt: Annotated[str, typer.Option("--format", "-f", help="tsv | csv | jsonl | markdown")] = "tsv",
    limit: Annotated[int, typer.Option("--limit")] = 200,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Export privacy-scrubbed Performance Matrix rows for sharing or spreadsheets."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())

    async def _export() -> str:
        async with Database(ws.db_path) as db:
            await db.migrate()
            rows = await query_local_matrix_rows(db, hw, limit=limit)
        low = fmt.lower().strip()
        if low == "csv":
            return export_matrix_csv(rows)
        if low == "jsonl":
            return export_matrix_jsonl(rows)
        if low == "markdown":
            return export_matrix_markdown(rows)
        return export_matrix_tsv(rows)

    typer.echo(asyncio.run(_export()), nl=False)


@power_app.command("sudoers")
def power_sudoers(
    user: Annotated[str | None, typer.Option("--user")] = None,
) -> None:
    """Print the minimal opt-in `/etc/sudoers.d/chassis` snippet for clamped power limiting."""
    typer.echo(render_sudoers_snippet(user=user), nl=False)


# ---------------------------------------------------------------------------
# `chassis update` subcommands
# ---------------------------------------------------------------------------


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
    slot_id: Annotated[str | None, typer.Option("--slot", help="Optional slot for engine canary")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Stage a candidate binary and run contract diffs + ephemeral canaries without touching live state."""
    from dataclasses import asdict

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_default_registry()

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
            slot = store.load_slot(slot_id) if slot_id else None
            art = ArtifactRegistry(ws, store).get_artifact(slot.artifact_id) if slot else None
            report = await mgr.assess(
                component=component,
                candidate_version=version,
                source=source,
                binary_relpath=binary_relpath,
                hw=hw,
                expected_sha256=expected_sha256,
                canary_slot=slot,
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
    """Atomically promote a staged version in upstream.lock.json (restarts llama-swap only if promoting llama-swap)."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=build_default_registry(),
                router_lifecycle=RouterLifecycleManager(ws, store.load_settings()),
            )
            return await mgr.promote(component=component, version=version, hw=hw)

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@update_app.command("rollback")
def update_rollback(
    component: Annotated[str, typer.Argument(help="Component ID to roll back to previous_version")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Atomically revert a component to its pinned previous_version."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=build_default_registry(),
                router_lifecycle=RouterLifecycleManager(ws, store.load_settings()),
            )
            return await mgr.rollback(component=component, hw=hw)

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


# ---------------------------------------------------------------------------
# `chassis plugin` subcommands
# ---------------------------------------------------------------------------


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


register_worker_commands(app)


if __name__ == "__main__":
    app()
