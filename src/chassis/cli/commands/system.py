"""Daemon, hardware, security, secrets, power, doctor, and top-level commands."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from chassis import __version__
from chassis.cli.common import (
    _build_env_info,
    _compile_quiet,
    _emit,
    _resolve_bind,
    _resolve_daemon_target,
    _run_daemon_foreground,
)
from chassis.cli.wizard.app import (
    ChassisWizardApp,
    run_non_interactive_wizard,
    run_plain_wizard,
    should_use_plain_mode,
)
from chassis.cli.wizard.state import (
    WizardConfig,
    load_wizard_config_yaml,
)
from chassis.core.config_store import ConfigStore
from chassis.core.models import default_api_roles
from chassis.core.network import connect_host_for_bind, format_http_url
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace, check_git_confinement_warnings
from chassis.db.engine import Database
from chassis.hardware.power import build_default_power_profiles, render_sudoers_snippet

daemon_app = typer.Typer(help="Supervise the Chassis control-plane daemon.", invoke_without_command=True)
hardware_app = typer.Typer(help="Probe host hardware.", no_args_is_help=True)
security_app = typer.Typer(help="Configure security, sandbox and bind mode.", no_args_is_help=True)
doctor_app = typer.Typer(help="Run environment and installation diagnostics.", no_args_is_help=True)
secrets_app = typer.Typer(help="Manage Chassis secrets.", no_args_is_help=True)
power_app = typer.Typer(help="Inspect GPU power bounds and opt-in Linux power helper.", no_args_is_help=True)

def root_callback() -> None:
    """Chassis CLI root."""


def version(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Print the Chassis version."""
    if as_json:
        ws = Workspace(chassis_home)
        typer.echo(
            json.dumps(
                {
                    "version": __version__,
                    "chassis_home": str(ws.root),
                    "resolution_source": ws.resolution_source,
                },
                indent=2,
            )
        )
        return
    typer.echo(f"chassis {__version__}")


def chassis_info(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show Chassis environment and installation info."""
    ws = Workspace(chassis_home)
    _emit(_build_env_info(ws), as_json, f"chassis {__version__} at {ws.root}")


@doctor_app.command("env")
def doctor_env(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Diagnose environment confinement and external binaries/caches."""
    import shutil as _sh

    ws = Workspace(chassis_home)
    payload = _build_env_info(ws)
    external_binaries: dict[str, str] = {}
    for name in ["llama-swap", "llama-server", "basalt", "strata", "ninfer-serve", "vllm"]:
        found = _sh.which(name)
        if found:
            resolved = Path(found).resolve()
            if not resolved.is_relative_to(ws.root):
                external_binaries[name] = str(resolved)
    candidates = [
        Path.home() / ".cache" / "huggingface",
        Path.home() / ".npm",
        Path.home() / ".cache" / "uv",
        Path.home() / ".local" / "share" / "uv",
    ]
    external_caches = [
        str(c) for c in candidates if c.exists() and not c.resolve().is_relative_to(ws.root)
    ]
    payload["external_binaries_on_path"] = external_binaries
    payload["external_caches_present"] = external_caches
    payload["clean_room_ready"] = not external_binaries and not payload["git_warnings"]
    _emit(payload, as_json, "Environment diagnostics")


def init(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home", help="Target CHASSIS_HOME directory")] = None,
    no_anim: Annotated[bool, typer.Option("--no-anim", help="Disable terminal frame animations")] = False,
    plain: Annotated[bool, typer.Option("--plain", help="Plain text mode (auto-enabled on NO_COLOR or non-TTY)")] = False,
    non_interactive: Annotated[
        bool,
        typer.Option("--non-interactive", help="Run headless using --config YAML or defaults"),
    ] = False,
    provision: Annotated[
        bool,
        typer.Option("--provision", help="Provision selected local engine binaries during headless/plain init"),
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="YAML config file for headless init")] = None,
    workspace_only: Annotated[bool, typer.Option("--workspace-only", help="Only create CHASSIS_HOME, migrate DB and init secrets/auth")] = False,
    home: Annotated[Path | None, typer.Option("--home", help="Alias for --chassis-home")] = None,
    ignore_system_binaries: Annotated[bool, typer.Option("--ignore-system-binaries", help="Ignore pre-installed LLM binaries on PATH during wizard setup")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON")] = False,
) -> None:
    """Run the guided hardware-adaptive Chassis setup wizard."""
    if home is not None:
        chassis_home = home
    if workspace_only:
        from chassis.core.models import RolesConfig, SettingsConfig
        ws = Workspace(chassis_home)
        ws.ensure_layout()
        store = ConfigStore(ws)
        if not ws.settings_json.exists():
            store.save_settings(SettingsConfig())
        if not ws.roles_yaml.exists():
            store.save_roles(RolesConfig(roles=default_api_roles()))
        secrets = SecretsStore(ws)
        secrets.ensure_router_admin_token()
        secrets.ensure_admin_token()
        if not ws.auth_yaml.exists():
            secrets.write_auth_keys([])
        async def _migrate():
            async with Database(ws.db_path) as db:
                return await db.migrate()
        applied = asyncio.run(_migrate())
        payload = {"chassis_home": str(ws.root), "workspace_only": True, "migrations_applied": applied, "secrets_env": str(ws.secrets_env), "auth_yaml": str(ws.auth_yaml), "has_router_admin_token": bool(secrets.get_secret("CHASSIS_ROUTER_ADMIN_TOKEN")), "has_admin_token": bool(secrets.get_admin_token()), "warnings": check_git_confinement_warnings(ws.root)}
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
        else:
            typer.echo(f"Workspace initialized at {ws.root}")
        return
    if non_interactive:
        if config is None and ignore_system_binaries:
            import tempfile

            import yaml as _yaml

            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as _tmp:
                _yaml.safe_dump({"ignore_system_binaries": True}, _tmp)
                config = Path(_tmp.name)
        summary = run_non_interactive_wizard(
            config, chassis_home=chassis_home, provision_local=provision
        )
        typer.echo(json.dumps(summary.model_dump(mode="json"), indent=2))
        return

    initial_cfg = load_wizard_config_yaml(config) if config is not None else WizardConfig()
    initial_cfg.ignore_system_binaries = ignore_system_binaries
    if chassis_home is not None:
        initial_cfg.chassis_home = str(chassis_home)

    if should_use_plain_mode(plain_flag=plain):
        _summary, text = run_plain_wizard(initial_cfg, provision_local=provision)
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


@daemon_app.callback(invoke_without_command=True)
def daemon_callback(ctx: typer.Context, host: Annotated[str | None, typer.Option("--host")] = None, port: Annotated[int | None, typer.Option("--port")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, foreground: Annotated[bool, typer.Option("--foreground")] = False, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    if ctx.invoked_subcommand is None:
        ws = Workspace(chassis_home)
        ws.ensure_layout()
        bh, bp = _resolve_bind(ws, host, port)
        _run_daemon_foreground(ws, bh, bp, as_json=as_json)

@daemon_app.command("start")
def daemon_start(host: Annotated[str | None, typer.Option("--host")] = None, port: Annotated[int | None, typer.Option("--port")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, foreground: Annotated[bool, typer.Option("--foreground")] = False, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.daemon import pidfile as pf
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    bh, bp = _resolve_bind(ws, host, port)
    if foreground:
        _run_daemon_foreground(ws, bh, bp, as_json=as_json)
        return
    st = pf.status_dict(ws)
    if st["running"] and st["healthy"]:
        _emit(st, as_json, f"Daemon already running (pid {st['pid']})")
        return
    if st["running"]:
        pf.stop_record(ws)
    admin_token = SecretsStore(ws).ensure_admin_token()
    pid = pf.spawn_daemon(ws, bh, bp)
    healthy = pf.wait_for_health(bh, bp, timeout_s=10.0, token=admin_token)
    rec = pf.read_pidfile(ws)
    payload = {"running": True, "healthy": healthy, "pid": rec.pid if rec else pid, "host": bh, "port": bp, "started_at": rec.started_at if rec else None, "process_start_time": rec.process_start_time if rec else None, "pid_file": str(pf.pid_file_path(ws)), "log_file": str(pf.daemon_log_path(ws))}
    _emit(payload, as_json, f"Daemon started (pid {payload['pid']}) at http://{bh}:{bp}")
    if not healthy:
        raise typer.Exit(code=1)

@daemon_app.command("stop")
def daemon_stop(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.daemon import pidfile as pf
    res = pf.stop_record(Workspace(chassis_home))
    _emit(res, as_json, "Daemon stopped" if res.get("stopped") else "Daemon not running")

@daemon_app.command("status")
def daemon_status(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.daemon import pidfile as pf
    st = pf.status_dict(Workspace(chassis_home))
    _emit(st, as_json, "Daemon running" if st["running"] else "Daemon not running")
    if not st["running"]:
        raise typer.Exit(code=1)

@daemon_app.command("restart")
def daemon_restart(host: Annotated[str | None, typer.Option("--host")] = None, port: Annotated[int | None, typer.Option("--port")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.daemon import pidfile as pf
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    bh, bp = _resolve_bind(ws, host, port)
    if pf.read_pidfile(ws) is not None:
        pf.stop_record(ws)
    admin_token = SecretsStore(ws).ensure_admin_token()
    pid = pf.spawn_daemon(ws, bh, bp)
    healthy = pf.wait_for_health(bh, bp, timeout_s=10.0, token=admin_token)
    rec = pf.read_pidfile(ws)
    payload = {"running": True, "healthy": healthy, "pid": rec.pid if rec else pid, "host": bh, "port": bp, "started_at": rec.started_at if rec else None, "process_start_time": rec.process_start_time if rec else None, "pid_file": str(pf.pid_file_path(ws)), "log_file": str(pf.daemon_log_path(ws))}
    _emit(payload, as_json, f"Daemon restarted (pid {payload['pid']})")
    if not healthy:
        raise typer.Exit(code=1)


def gui(host: Annotated[str | None, typer.Option("--host")] = None, port: Annotated[int | None, typer.Option("--port")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not launch system web browser")] = False, no_open: Annotated[bool, typer.Option("--no-open", help="Do not open browser")] = False, foreground: Annotated[bool, typer.Option("--foreground", help="Run daemon in foreground")] = False, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Launch the Chassis control plane and open the lightweight Web SPA."""
    import webbrowser

    from chassis.daemon import pidfile as pf
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    bh, bp = _resolve_bind(ws, host, port)
    url = format_http_url(connect_host_for_bind(bh), bp)
    if foreground:
        typer.echo(f"Chassis Web UI listening at {url}")
        if not (no_browser or no_open):
            webbrowser.open(url)
        _run_daemon_foreground(ws, bh, bp, as_json=as_json)
        return
    st = pf.status_dict(ws)
    healthy = bool(st["running"] and st["healthy"])
    error_msg: str | None = None
    if not healthy:
        if st["running"]:
            pf.stop_record(ws)
        try:
            admin_token = SecretsStore(ws).ensure_admin_token()
            pf.spawn_daemon(ws, bh, bp)
            healthy = pf.wait_for_health(bh, bp, timeout_s=10.0, token=admin_token)
            if not healthy:
                error_msg = f"Daemon failed health check at {url}"
        except Exception as exc:
            healthy = False
            error_msg = str(exc)
    if not healthy:
        payload = {"url": url, "host": bh, "port": bp, "running": False, "healthy": False, "error": error_msg or "Daemon failed to start"}
        _emit(payload, as_json, f"Failed to start Chassis daemon: {payload['error']}")
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps({"url": url, "host": bh, "port": bp, "running": True, "healthy": True}, indent=2))
    else:
        typer.echo(f"Chassis Web UI listening at {url}")
    if not (no_browser or no_open):
        webbrowser.open(url)


@power_app.command("verify")
def power_verify(
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON report")] = False,
    helper_path: Annotated[Path | None, typer.Option("--helper-path")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Verify installed chassis-priv-helper SHA-256 against the bundled helper."""
    from chassis.hardware.power import verify_priv_helper
    report = verify_priv_helper(helper_path)
    if json_output:
        typer.echo(json.dumps(report, indent=2))
    elif report["ok"]:
        typer.echo(f"OK: {report['path']} sha256={report['sha256']}")
    else:
        typer.echo(f"MISMATCH: {report['path']} sha256={report['sha256']} expected={report['expected_sha256']}", err=True)
        for step in report["remediation"]:
            typer.echo(f"  {step}", err=True)
    raise typer.Exit(code=0 if report["ok"] else 1)


@power_app.command("sudoers")
def power_sudoers(
    user: Annotated[str | None, typer.Option("--user")] = None,
    helper_path: Annotated[Path | None, typer.Option("--helper-path")] = None,
) -> None:
    """Print the minimal opt-in `/etc/sudoers.d/chassis` snippet for clamped power limiting."""
    typer.echo(render_sudoers_snippet(user=user, helper_path=helper_path), nl=False)


def _has_configured_power_profiles(profiles: Any) -> bool:
    """Return True if at least one power profile already has per-GPU wattage limits."""
    if not isinstance(profiles, list):
        return False
    for profile in profiles:
        limits = profile.get("limits_w") if isinstance(profile, dict) else getattr(profile, "limits_w", None)
        if isinstance(limits, dict) and len(limits) > 0:
            return True
    return False


def _seed_default_power_profiles(ws: Workspace, store: ConfigStore, settings: Any) -> list[Any]:
    hw = store.load_hardware()
    if hw is None:
        import chassis.cli.main as _cli_main

        hw = _cli_main.probe_hardware(settings)
    if hw.gpus:
        return build_default_power_profiles(hw)
    return list(settings.power_profiles)


def _apply_power_setting(
    ws: Workspace,
    *,
    enabled: bool,
    psu_cap_w: int | None,
    seed_profiles: bool,
    reset_profiles: bool = False,
    as_json: bool = False,
) -> dict:
    store = ConfigStore(ws)
    settings = store.load_settings()
    settings.power_enabled = enabled
    if psu_cap_w is not None:
        settings.power_psu_cap_w = psu_cap_w
    elif not enabled:
        settings.power_psu_cap_w = None
    if not enabled:
        settings.active_power_profile = None
    if seed_profiles and (reset_profiles or not _has_configured_power_profiles(settings.power_profiles)):
        settings.power_profiles = _seed_default_power_profiles(ws, store, settings)
    payload = {
        "power_enabled": settings.power_enabled,
        "power_psu_cap_w": settings.power_psu_cap_w,
        "power_profiles": [p.model_dump(mode="json") for p in settings.power_profiles],
        "chassis_home": str(ws.root),
    }
    import chassis.cli.main as _cli_main

    power_fields = {"power_enabled", "power_psu_cap_w", "power_profiles", "active_power_profile"}
    local_dump = settings.model_dump(mode="json")

    reached_status, ws_matches = _resolve_daemon_target(
        ws, as_json=as_json, error_context={**payload, "source": "daemon"}
    )
    if reached_status:
        if ws_matches is False:
            store.save_settings(settings)
            return {**payload, "source": "local", "daemon_skipped": "daemon is bound to a different workspace"}

        reached, status_code, daemon_settings = _cli_main._try_daemon_request(
            ws, "GET", "/api/v1/settings"
        )
        if not reached:
            store.save_settings(settings)
            return {**payload, "source": "local"}
        if not (200 <= status_code < 300 and isinstance(daemon_settings, dict)):
            detail = daemon_settings.get("detail", daemon_settings) if isinstance(daemon_settings, dict) else daemon_settings
            _emit({**payload, "source": "daemon", "error": f"Daemon settings read failed ({status_code}): {detail}"}, as_json, f"Daemon settings read failed ({status_code}): {detail}")
            raise typer.Exit(code=1)
        # Defense-in-depth fallback for daemons that do not report chassis_home:
        # only mutate when every non-power field already matches this workspace.
        if ws_matches is None and any(
            daemon_settings.get(k) != local_dump.get(k) for k in set(local_dump) - power_fields
        ):
            store.save_settings(settings)
            return {**payload, "source": "local", "daemon_skipped": "daemon settings do not match this workspace"}
        body = dict(daemon_settings)
        daemon_profiles = daemon_settings.get("power_profiles")
        if (not seed_profiles and isinstance(daemon_profiles, list)) or (
            seed_profiles and not reset_profiles and _has_configured_power_profiles(daemon_profiles)
        ):
            effective_profiles = daemon_profiles
        elif seed_profiles and not _has_configured_power_profiles(settings.power_profiles):
            seeded = _seed_default_power_profiles(ws, store, settings)
            effective_profiles = [p.model_dump(mode="json") for p in seeded]
        else:
            effective_profiles = local_dump["power_profiles"]
        body.update(
            {
                "power_enabled": local_dump["power_enabled"],
                "power_psu_cap_w": local_dump["power_psu_cap_w"],
                "power_profiles": effective_profiles,
                "active_power_profile": (
                    None
                    if not enabled
                    else daemon_settings.get("active_power_profile", local_dump["active_power_profile"])
                ),
            }
        )
        reached_put, status_put, daemon_payload = _cli_main._try_daemon_request(
            ws, "PUT", "/api/v1/settings", json_body=body
        )
        if not reached_put:
            store.save_settings(settings)
            return {**payload, "source": "local"}
        if 200 <= status_put < 300 and isinstance(daemon_payload, dict):
            return {**payload, "power_profiles": effective_profiles, "source": "daemon"}
        detail = daemon_payload.get("detail", daemon_payload) if isinstance(daemon_payload, dict) else daemon_payload
        _emit({**payload, "source": "daemon", "error": f"Daemon settings update failed ({status_put}): {detail}"}, as_json, f"Daemon settings update failed ({status_put}): {detail}")
        raise typer.Exit(code=1)
    store.save_settings(settings)
    return {**payload, "source": "local"}


def _power_unavailable(ws: Workspace, as_json: bool) -> None:
    payload = {
        "available": False,
        "error": "Power limiting is only available on Linux (privileged helper + sudoers); settings were not changed.",
        "chassis_home": str(ws.root),
    }
    _emit(payload, as_json, "Power limiting is only available on Linux.")
    raise typer.Exit(code=1)


@power_app.command("enable")
def power_enable(
    psu_cap: Annotated[int | None, typer.Option("--psu-cap", help="Optional rig-wide PSU power cap in watts")] = None,
    reset_profiles: Annotated[bool, typer.Option("--reset-profiles", help="Re-seed Silent/Balanced/Max Perf profiles from probed GPU bounds, replacing any existing profiles")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Enable power limiting, preserving existing profiles (or seeding defaults if none exist)."""
    if not sys.platform.startswith("linux"):
        _power_unavailable(Workspace(chassis_home), as_json)
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    payload = _apply_power_setting(
        ws,
        enabled=True,
        psu_cap_w=psu_cap,
        seed_profiles=True,
        reset_profiles=reset_profiles,
        as_json=as_json,
    )
    _emit(payload, as_json, "Power limiting enabled")


@power_app.command("disable")
def power_disable(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Disable power limiting (telemetry-only; profiles are kept for a later re-enable)."""
    if not sys.platform.startswith("linux"):
        _power_unavailable(Workspace(chassis_home), as_json)
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    payload = _apply_power_setting(ws, enabled=False, psu_cap_w=None, seed_profiles=False, as_json=as_json)
    _emit(payload, as_json, "Power limiting disabled")


@secrets_app.command("set")
def secrets_set(
    key: Annotated[str, typer.Argument()],
    from_stdin: Annotated[bool, typer.Option("--stdin", help="Read secret value from stdin")] = False,
    from_file: Annotated[Path | None, typer.Option("--from-file", help="Read secret value from a file")] = None,
    prompt: Annotated[bool, typer.Option("--prompt", help="Prompt interactively with hidden input")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Set a secret value (via --prompt, --stdin, or --from-file; value never echoed)."""
    import getpass as _getpass

    if from_stdin:
        value = sys.stdin.read().rstrip("\r\n")
    elif from_file is not None:
        value = from_file.read_text(encoding="utf-8").rstrip("\r\n")
    elif prompt or sys.stdin.isatty():
        value = _getpass.getpass(f"Enter value for {key} (input hidden): ").rstrip("\r\n")
    else:
        typer.echo("Provide --prompt, --stdin, or --from-file", err=True)
        raise typer.Exit(code=1)
    if not value:
        typer.echo("Secret value is empty", err=True)
        raise typer.Exit(code=1)
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    SecretsStore(ws).set_secret(key, value)
    _emit({"key": key, "set": True, "length": len(value), "secrets_env": str(ws.secrets_env)}, as_json, f"Set secret {key}")


@secrets_app.command("status")
def secrets_status(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show secret presence/lengths without echoing values."""
    ws = Workspace(chassis_home)
    store = SecretsStore(ws)
    env = store.load_env()
    auth_keys = store.load_auth_keys()
    _emit(
        {
            "secrets_env": str(ws.secrets_env),
            "secrets": {k: {"present": True, "length": len(v)} for k, v in env.items()},
            "auth_yaml": str(ws.auth_yaml),
            "auth_key_count": len(auth_keys),
        },
        as_json,
        "Secrets status",
    )


@secrets_app.command("unset")
def secrets_unset(
    key: Annotated[str, typer.Argument()],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Delete a secret by key."""
    ws = Workspace(chassis_home)
    removed = SecretsStore(ws).delete_secret(key)
    _emit({"key": key, "removed": removed}, as_json, f"Removed secret {key}" if removed else f"Secret {key} not present")


@secrets_app.command("rotate-admin-token")
def secrets_rotate_admin_token(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Rotate CHASSIS_ADMIN_TOKEN (invalidates all existing tokens & browser sessions; raw value never echoed)."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    raw = SecretsStore(ws).rotate_admin_token()
    _emit(
        {
            "key": "CHASSIS_ADMIN_TOKEN",
            "rotated": True,
            "length": len(raw),
            "secrets_env": str(ws.secrets_env),
        },
        as_json,
        "Rotated CHASSIS_ADMIN_TOKEN (all previous tokens and browser sessions invalidated)",
    )


@secrets_app.command("mint-router-key")
def secrets_mint_router_key(
    save_as_env: Annotated[bool, typer.Option("--save-as-env/--no-save-as-env")] = True,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Mint a router API key (raw value never echoed)."""
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reached, sc, payload = _cli_main._try_daemon_request(ws, "POST", "/api/v1/network/router-keys", json_body={})
    if reached and not (200 <= sc < 300):
        _emit({"minted": False, "error": f"Daemon error ({sc}): {payload.get('detail', payload) if isinstance(payload, dict) else payload}"}, as_json, f"Daemon error ({sc})")
        raise typer.Exit(code=1)
    if reached and 200 <= sc < 300 and isinstance(payload, dict):
        raw = payload.get("key") or ""
        hashed = payload.get("hash_prefix", "")
        if save_as_env and raw:
            SecretsStore(ws).set_secret("CHASSIS_ROUTER_API_KEY", raw)
        _emit({"minted": True, "saved_as": "CHASSIS_ROUTER_API_KEY" if save_as_env else None, "hash_prefix": hashed, "auth_yaml": str(ws.auth_yaml)}, as_json, "Minted router API key")
        return
    raw, hashed = SecretsStore(ws).add_router_api_key()
    if save_as_env:
        SecretsStore(ws).set_secret("CHASSIS_ROUTER_API_KEY", raw)
    store = ConfigStore(ws)
    s = store.load_settings()
    if s.router_auth_enabled is False:
        s.router_auth_enabled = True
        store.save_settings(s)
    _emit(
        {
            "minted": True,
            "saved_as": "CHASSIS_ROUTER_API_KEY" if save_as_env else None,
            "hash_prefix": hashed[:19],
            "auth_yaml": str(ws.auth_yaml),
        },
        as_json,
        "Minted router API key",
    )


@hardware_app.command("probe")
def hardware_probe(
    save: Annotated[bool, typer.Option("--save")] = False,
    display_headroom_mib: Annotated[int | None, typer.Option("--display-headroom-mib", min=0, help="Reserved VRAM headroom (MiB) for display-attached GPUs")] = None,
    headless_headroom_mib: Annotated[int | None, typer.Option("--headless-headroom-mib", min=0, help="Reserved VRAM headroom (MiB) for headless GPUs")] = None,
    host_ram_reserve_mib: Annotated[int | None, typer.Option("--host-ram-reserve-mib", min=0, help="Host RAM reserve (MiB) kept free for the OS")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    settings_changed = False
    if display_headroom_mib is not None:
        settings.display_gpu_headroom_mib = display_headroom_mib
        settings_changed = True
    if headless_headroom_mib is not None:
        settings.headless_gpu_headroom_mib = headless_headroom_mib
        settings_changed = True
    if host_ram_reserve_mib is not None:
        settings.host_ram_reserve_mib = host_ram_reserve_mib
        settings_changed = True
    hw = _cli_main.probe_hardware(settings)
    if save:
        if settings_changed:
            store.save_settings(settings)
        store.save_hardware(hw)
    _emit(hw.model_dump(mode="json"), as_json, f"Probed {len(hw.gpus)} GPU(s)")


def migrate(reconcile_role: Annotated[list[str] | None, typer.Option("--reconcile-role", help="Repeatable OLD=NEW role alias reconciliation")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.core.migration import migrate_workspace_v2
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    aliases: dict[str, str] = {}
    for item in reconcile_role or []:
        if "=" not in item:
            _emit({"error": f"Invalid --reconcile-role {item!r}: expected OLD=NEW"}, as_json, f"Invalid --reconcile-role {item!r}: expected OLD=NEW")
            raise typer.Exit(code=1)
        old, new = item.split("=", 1)
        aliases[old.strip()] = new.strip()
    report = migrate_workspace_v2(ws, reconcile_role_aliases=aliases or None)
    validated, validation_error, warnings = (None, None, [])
    if report.changed:
        validated, validation_error, warnings = _compile_quiet(ws, ConfigStore(ws))
    payload = {**asdict(report), "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}
    _emit(payload, as_json, f"Migration {'completed' if report.changed else 'no changes'}: {len(report.migrated_configs)} config(s), {len(report.migrated_roles)} role(s)")


@security_app.command("configure")
def security_configure(
    sandbox: Annotated[str | None, typer.Option("--sandbox", help="Worker sandbox profile: on/off (omit to keep current)")] = None,
    bind: Annotated[str | None, typer.Option("--bind", help="Daemon bind mode: localhost, lan, tailscale, or IP (omit to keep current)")] = None,
    allowed_lan_host: Annotated[list[str] | None, typer.Option("--allowed-lan-host", help="Repeatable allowed LAN Host header (replaces list when provided)")] = None,
    tailscale_hostname: Annotated[str | None, typer.Option("--tailscale-hostname", help="Tailscale MagicDNS hostname (e.g. my-rig.tail1234.ts.net)")] = None,
    require_local_auth: Annotated[bool | None, typer.Option("--require-local-auth/--no-require-local-auth", help="Require CHASSIS_ADMIN_TOKEN on localhost (omit to keep current)")] = None,
    require_remote_auth: Annotated[bool | None, typer.Option("--require-remote-auth/--no-require-remote-auth", help="Require CHASSIS_ADMIN_TOKEN on remote/LAN requests (omit to keep current)")] = None,
    rotate_admin_token: Annotated[bool, typer.Option("--rotate-admin-token", help="Rotate CHASSIS_ADMIN_TOKEN, invalidating existing sessions")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    s = store.load_settings()
    if sandbox is not None:
        s.sandbox_default = "linux_bwrap_offline" if sandbox.lower() in {"on", "true", "bwrap", "linux_bwrap_offline"} else "direct"
    if bind is not None:
        b = bind.lower()
        if b in {"localhost", "127.0.0.1", "::1"}:
            s.daemon_host = "127.0.0.1"
            s.router_host = "127.0.0.1"
            s.lan_enabled = False
            s.tailscale_enabled = False
        elif b in {"lan", "0.0.0.0", "non-localhost", "non_localhost"}:
            s.daemon_host = "0.0.0.0"
            s.router_host = "0.0.0.0"
            s.lan_enabled = True
            s.tailscale_enabled = False
        elif b in {"tailscale", "tailscale-serve"}:
            s.daemon_host = "127.0.0.1"
            s.router_host = "127.0.0.1"
            s.lan_enabled = False
            s.tailscale_enabled = True
        else:
            s.daemon_host = bind
    else:
        b = "tailscale" if s.tailscale_enabled else ("lan" if s.lan_enabled else "localhost")
    if allowed_lan_host is not None:
        s.allowed_lan_hosts = list(dict.fromkeys(h.strip() for h in allowed_lan_host if h.strip()))
    if tailscale_hostname is not None:
        s.tailscale_hostname = tailscale_hostname.strip() or None
    if require_local_auth is not None:
        s.require_local_auth = require_local_auth
    if require_remote_auth is not None:
        s.require_remote_auth = require_remote_auth
    import chassis.cli.main as _cli_main
    secrets = SecretsStore(ws)
    if rotate_admin_token:
        secrets.rotate_admin_token()
    else:
        secrets.ensure_admin_token()
    reached, sc, payload = _cli_main._try_daemon_request(ws, "PUT", "/api/v1/settings", json_body=s.model_dump(mode="json"))
    if reached and not (200 <= sc < 300):
        _emit({"error": f"Daemon error ({sc}): {payload.get('detail', payload) if isinstance(payload, dict) else payload}"}, as_json, f"Daemon error ({sc})")
        raise typer.Exit(code=1)
    if not reached:
        store.save_settings(s)
    payload: dict[str, Any] = {
        "sandbox": s.sandbox_default,
        "bind": b,
        "daemon_host": s.daemon_host,
        "allowed_lan_hosts": s.allowed_lan_hosts,
        "require_local_auth": s.require_local_auth,
        "require_remote_auth": s.require_remote_auth,
        "lan_enabled": s.lan_enabled,
        "tailscale_enabled": s.tailscale_enabled,
        "tailscale_hostname": s.tailscale_hostname,
        "admin_token_configured": bool(secrets.get_admin_token()),
        "admin_token_rotated": rotate_admin_token,
    }
    if s.tailscale_enabled:
        payload["tailscale_serve_commands"] = [
            f"tailscale serve --bg --https=443 http://127.0.0.1:{s.daemon_port}",
            f"tailscale serve --bg --https=8443 http://127.0.0.1:{s.router_port}",
        ]
    _emit(payload, as_json, "Security configured")


def register_top_level_commands(app: typer.Typer) -> None:
    """Register the root callback and top-level commands on *app*."""
    app.callback()(root_callback)
    app.command()(version)
    app.command("info")(chassis_info)
    app.command()(init)
    app.command()(gui)
    app.command("migrate")(migrate)
