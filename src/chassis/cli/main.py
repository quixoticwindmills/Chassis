"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

import sys

if len(sys.argv) > 1 and sys.argv[1] in {"_worker", "_worker-stop", "_sandbox-init"}:
    import typer as _typer

    from chassis.cli.worker_cmds import register_worker_commands as _register_worker_commands

    _fast_app = _typer.Typer(name="chassis", no_args_is_help=True)
    _register_worker_commands(_fast_app)
    _fast_app()
    raise SystemExit(0)

import typer
import uvicorn  # noqa: F401  # re-exported for monkeypatching in tests

from chassis.cli.commands.bench import bench_app
from chassis.cli.commands.configs import config_app, role_app
from chassis.cli.commands.engines import engine_app
from chassis.cli.commands.library import library_app, lora_app, template_app
from chassis.cli.commands.router_updates import plugin_app, router_app, update_app
from chassis.cli.commands.system import (
    daemon_app,
    doctor_app,
    hardware_app,
    power_app,
    register_top_level_commands,
    secrets_app,
    security_app,
)
from chassis.cli.commands.tags import tag_app
from chassis.cli.common import DaemonProxySession, _try_daemon_request  # noqa: F401  # re-exported for monkeypatching
from chassis.cli.worker_cmds import register_worker_commands
from chassis.daemon.app import create_app  # noqa: F401  # re-exported for monkeypatching
from chassis.hardware.probe import probe_hardware  # noqa: F401  # re-exported for monkeypatching
from chassis.updates.canary import run_engine_canary  # noqa: F401  # re-exported for monkeypatching

__all__ = [
    "app",
    "main",
    "power_app",
    "_try_daemon_request",
    "DaemonProxySession",
    "probe_hardware",
    "run_engine_canary",
    "create_app",
    "uvicorn",
]

app = typer.Typer(
    name="chassis",
    help="Hardware-adaptive local LLM serving and optimization control plane.",
    no_args_is_help=True,
)

register_top_level_commands(app)

app.add_typer(daemon_app, name="daemon")
app.add_typer(hardware_app, name="hardware")
app.add_typer(library_app, name="library")
app.add_typer(config_app, name="config")
app.add_typer(security_app, name="security")
app.add_typer(router_app, name="router")
app.add_typer(template_app, name="template")
app.add_typer(lora_app, name="lora")
app.add_typer(role_app, name="role")
app.add_typer(tag_app, name="tag")
app.add_typer(bench_app, name="bench")
app.add_typer(power_app, name="power")
app.add_typer(update_app, name="update")
app.add_typer(plugin_app, name="plugin")
app.add_typer(engine_app, name="engine")
app.add_typer(doctor_app, name="doctor")
app.add_typer(secrets_app, name="secrets")

register_worker_commands(app)


def main() -> None:
    """Entry point for the `chassis` console script."""
    app()


if __name__ == "__main__":
    app()
