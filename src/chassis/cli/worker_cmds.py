"""Hidden internal CLI commands: `chassis _worker`, `_worker-stop`, and `_sandbox-init`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer

from chassis.worker.containment_windows import signal_windows_worker_stop
from chassis.worker.sandbox_init import run_sandbox_init
from chassis.worker.supervisor import run_worker_from_cli


def register_worker_commands(app: typer.Typer) -> None:
    """Attach hidden worker supervisor subcommands to the root Typer app."""

    @app.command(name="_worker", hidden=True)
    def worker_cmd(
        config: Annotated[str, typer.Option("--config", help="Config ID to supervise")],
        port: Annotated[int, typer.Option("--port", help="Loopback TCP port assigned by router")],
        chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
        spec_file: Annotated[Path | None, typer.Option("--spec-file")] = None,
        no_systemd: Annotated[bool, typer.Option("--no-systemd")] = False,
        nonce: Annotated[str | None, typer.Option("--nonce")] = None,
    ) -> None:
        """Supervise an inference engine worker process with isolation and NVML cleanup."""
        rc = asyncio.run(
            run_worker_from_cli(
                config_id=config,
                port=port,
                chassis_home=chassis_home,
                spec_file=spec_file,
                prefer_systemd=not no_systemd,
                nonce=nonce,
            )
        )
        raise typer.Exit(code=rc)

    @app.command(name="_worker-stop", hidden=True)
    def worker_stop_cmd(
        config: Annotated[str, typer.Option("--config", help="Config ID to signal")],
        port: Annotated[int, typer.Option("--port", help="Port of the running worker")],
        chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
        nonce: Annotated[str | None, typer.Option("--nonce")] = None,
    ) -> None:
        """Signal a Windows worker's named Win32 stop Event cleanly (idempotent)."""
        _ = chassis_home
        try:
            signal_windows_worker_stop(config, port, nonce=nonce)
        except (OSError, FileNotFoundError):
            # Already-exited worker or missing stop event is a clean idempotent stop
            return

    @app.command(
        name="_sandbox-init",
        hidden=True,
        context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    )
    def sandbox_init_cmd(
        ctx: typer.Context,
        uds: Annotated[Path, typer.Option("--uds", help="Sandbox Unix domain socket path")],
        inner_port: Annotated[int, typer.Option("--inner-port", help="Inner engine loopback TCP port")],
    ) -> None:
        """In-sandbox PID-1 stub bridging UDS <-> sandbox 127.0.0.1:<inner_port>."""
        cmd = list(ctx.args)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        rc = asyncio.run(run_sandbox_init(uds, inner_port, cmd))
        raise typer.Exit(code=rc)
