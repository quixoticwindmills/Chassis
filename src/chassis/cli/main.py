"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from chassis import __version__
from chassis.cli.worker_cmds import register_worker_commands
from chassis.core.config_store import ConfigStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app

app = typer.Typer(
    name="chassis",
    help="Hardware-adaptive local LLM serving and optimization control plane.",
    no_args_is_help=True,
)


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


register_worker_commands(app)


if __name__ == "__main__":
    app()
