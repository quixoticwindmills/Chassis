"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

import typer

from chassis import __version__
from chassis.cli.worker_cmds import register_worker_commands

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


register_worker_commands(app)


if __name__ == "__main__":
    app()
