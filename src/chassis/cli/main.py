"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from chassis import __version__
from chassis.cli.worker_cmds import register_worker_commands
from chassis.core.config_store import ConfigStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.engines.registry import build_default_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry, validate_template_dialect

app = typer.Typer(
    name="chassis",
    help="Hardware-adaptive local LLM serving and optimization control plane.",
    no_args_is_help=True,
)
template_app = typer.Typer(help="Manage versioned .jinja chat templates.", no_args_is_help=True)
lora_app = typer.Typer(help="Manage typed GGUF/PEFT LoRA adapters.", no_args_is_help=True)
role_app = typer.Typer(help="Inspect and switch RoleAliases & Rig Operating Modes.", no_args_is_help=True)

app.add_typer(template_app, name="template")
app.add_typer(lora_app, name="lora")
app.add_typer(role_app, name="role")


@app.callback()
def main() -> None:
    """Chassis CLI root."""


@app.command()
def version() -> None:
    """Print the Chassis version."""
    typer.echo(f"chassis {__version__}")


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


register_worker_commands(app)


if __name__ == "__main__":
    app()
