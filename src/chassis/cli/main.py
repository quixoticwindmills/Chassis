"""Top-level CLI entrypoint for `chassis`."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote as _url_quote

if len(sys.argv) > 1 and sys.argv[1] in {"_worker", "_worker-stop", "_sandbox-init"}:
    import typer as _typer

    from chassis.cli.worker_cmds import register_worker_commands as _register_worker_commands

    _fast_app = _typer.Typer(name="chassis", no_args_is_help=True)
    _register_worker_commands(_fast_app)
    _fast_app()
    raise SystemExit(0)

import contextlib

import typer
import uvicorn
import yaml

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
from chassis.core.models import (
    ApiRole,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    KvQuant,
    RolesConfig,
    RunConfig,
    default_api_roles,
)
from chassis.core.network import connect_host_for_bind, format_http_url
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import (
    Workspace,
    WorkspaceError,
    check_git_confinement_warnings,
    default_chassis_home,
    detect_git_repo_root,
)
from chassis.daemon.app import create_app
from chassis.db.engine import Database
from chassis.ecosystem.plugins import (
    PluginManager,
    build_comfyui_router_model_config,
    load_builtin_manifest,
)
from chassis.engines.declarative import validate_manifest_expressions
from chassis.engines.manifest import (
    ManifestLoadError,
    export_engine_manifest_json_schema,
    load_builtin_raw_manifests,
    load_user_raw_manifests,
    resolve_engine_manifests,
)
from chassis.engines.provisioner import EngineProvisioner
from chassis.engines.registry import build_registry
from chassis.hardware.power import render_sudoers_snippet
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry, validate_template_dialect
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.updates.canary import run_engine_canary
from chassis.updates.manager import UpdateManager

app = typer.Typer(
    name="chassis",
    help="Hardware-adaptive local LLM serving and optimization control plane.",
    no_args_is_help=True,
)
template_app = typer.Typer(help="Manage versioned .jinja chat templates.", no_args_is_help=True)
lora_app = typer.Typer(help="Manage typed GGUF/PEFT LoRA adapters.", no_args_is_help=True)
role_app = typer.Typer(help="Manage API Roles (stable launchable model endpoints).", no_args_is_help=True)
bench_app = typer.Typer(help="Run pause-isolated benchmarks and export Performance Matrix sheets.", no_args_is_help=True)
power_app = typer.Typer(help="Inspect GPU power bounds and opt-in Linux power helper.", no_args_is_help=True)
update_app = typer.Typer(help="Stage, assess, promote, and roll back upstream engines and llama-swap.", no_args_is_help=True)
plugin_app = typer.Typer(help="Manage tab-based plugins (Chariot, Canary, ComfyUI, third-party).", no_args_is_help=True)
engine_app = typer.Typer(help="Manage declarative inference engine manifests, forks, and provisioning.", no_args_is_help=True)
daemon_app = typer.Typer(help="Supervise the Chassis control-plane daemon.", invoke_without_command=True)
hardware_app = typer.Typer(help="Probe host hardware.", no_args_is_help=True)
library_app = typer.Typer(help="Manage model library roots, scans, starters and downloads.", no_args_is_help=True)
config_app = typer.Typer(help="Manage runnable model configs.", no_args_is_help=True)
security_app = typer.Typer(help="Configure security, sandbox and bind mode.", no_args_is_help=True)
router_app = typer.Typer(help="Manage decoupled llama-swap router.", no_args_is_help=True)
doctor_app = typer.Typer(help="Run environment and installation diagnostics.", no_args_is_help=True)
secrets_app = typer.Typer(help="Manage Chassis secrets.", no_args_is_help=True)
app.add_typer(daemon_app, name="daemon")
app.add_typer(hardware_app, name="hardware")
app.add_typer(library_app, name="library")
app.add_typer(config_app, name="config")
app.add_typer(security_app, name="security")
app.add_typer(router_app, name="router")

app.add_typer(template_app, name="template")
app.add_typer(lora_app, name="lora")
app.add_typer(role_app, name="role")
app.add_typer(bench_app, name="bench")
app.add_typer(power_app, name="power")
app.add_typer(update_app, name="update")
app.add_typer(plugin_app, name="plugin")
app.add_typer(engine_app, name="engine")
app.add_typer(doctor_app, name="doctor")
app.add_typer(secrets_app, name="secrets")


@app.callback()
def main() -> None:
    """Chassis CLI root."""


@app.command()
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


def _build_env_info(ws: Workspace) -> dict[str, Any]:
    confined = ws.confined_env({})
    lock = ConfigStore(ws).load_upstream_lock()
    provisioned: dict[str, Any] = {}
    for component_id, c in lock.components.items():
        try:
            resolved: Path | None = ws.resolve_component_binary(lock, component_id)
        except Exception:
            resolved = None
        provisioned[component_id] = {
            "active_version": c.active_version,
            "local_binary": c.local_binary,
            "resolved_binary": str(resolved) if resolved else None,
        }
    repo = detect_git_repo_root(ws.root)
    return {
        "version": __version__,
        "chassis_home": str(ws.root),
        "resolution_source": ws.resolution_source,
        "default_chassis_home": str(default_chassis_home()),
        "git_repo_root": str(repo) if repo else None,
        "git_warnings": check_git_confinement_warnings(ws.root),
        "confined_env": {
            key: confined[key]
            for key in (
                "CHASSIS_HOME",
                "UV_PYTHON_INSTALL_DIR",
                "UV_CACHE_DIR",
                "HF_HOME",
                "HF_HUB_CACHE",
                "NPM_CONFIG_CACHE",
                "XDG_CACHE_HOME",
            )
            if key in confined
        },
        "provisioned_components": provisioned,
    }


@app.command("info")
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


@app.command()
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
        secrets.ensure_daemon_token()
        secrets.write_auth_keys([])
        async def _migrate():
            async with Database(ws.db_path) as db:
                return await db.migrate()
        applied = asyncio.run(_migrate())
        payload = {"chassis_home": str(ws.root), "workspace_only": True, "migrations_applied": applied, "secrets_env": str(ws.secrets_env), "auth_yaml": str(ws.auth_yaml), "has_router_admin_token": bool(secrets.get_secret("CHASSIS_ROUTER_ADMIN_TOKEN")), "has_daemon_token": bool(secrets.get_secret("CHASSIS_DAEMON_TOKEN")), "warnings": check_git_confinement_warnings(ws.root)}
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


def _run_daemon_foreground(ws, bind_host, bind_port, *, as_json=False):
    from chassis.daemon.pidfile import clear_pidfile, write_pidfile
    write_pidfile(ws, host=bind_host, port=bind_port)
    try:
        uvicorn.run(create_app(workspace=ws), host=bind_host, port=bind_port, log_level="info")
    finally:
        clear_pidfile(ws)

def _resolve_bind(ws, host, port):
    settings = ConfigStore(ws).load_settings()
    return host or settings.daemon_host, port or settings.daemon_port

def _emit(payload, as_json, text=""):
    if as_json:
        typer.echo(json.dumps(payload, indent=2, default=str))
    elif text:
        typer.echo(text)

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
    pid = pf.spawn_daemon(ws, bh, bp)
    healthy = pf.wait_for_health(bh, bp, timeout_s=10.0)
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
    pid = pf.spawn_daemon(ws, bh, bp)
    healthy = pf.wait_for_health(bh, bp, timeout_s=10.0)
    rec = pf.read_pidfile(ws)
    payload = {"running": True, "healthy": healthy, "pid": rec.pid if rec else pid, "host": bh, "port": bp, "started_at": rec.started_at if rec else None, "process_start_time": rec.process_start_time if rec else None, "pid_file": str(pf.pid_file_path(ws)), "log_file": str(pf.daemon_log_path(ws))}
    _emit(payload, as_json, f"Daemon restarted (pid {payload['pid']})")
    if not healthy:
        raise typer.Exit(code=1)

@app.command()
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
            pf.spawn_daemon(ws, bh, bp)
            healthy = pf.wait_for_health(bh, bp, timeout_s=10.0)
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
        from chassis.core.secrets import SecretsStore
        from chassis.library.egress_watchdog import EgressWatchdog

        settings = ConfigStore(ws).load_settings()
        hf_token = SecretsStore(ws).get_secret("HF_TOKEN")

        async def _fetch():
            watchdog = EgressWatchdog(allowlist=settings.egress_allowlist)
            proxy_url = await watchdog.start()
            try:
                return await reg.import_from_hf(
                    source,
                    filename=filename,
                    template_id=template_id,
                    hf_token=hf_token,
                    proxy_url=proxy_url,
                )
            finally:
                await watchdog.stop()

        rec = asyncio.run(_fetch())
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
    store = ConfigStore(ws)
    eng_reg = build_registry(ws)
    art_reg = ArtifactRegistry(ws, store, engine_registry=eng_reg)
    art = art_reg.get_artifact(artifact_id)
    if art is None:
        typer.echo(f"Artifact {artifact_id!r} not found", err=True)
        raise typer.Exit(code=1)
    adapter = eng_reg.get(engine)
    matches = LoraRegistry(ws).compatible_for(art, adapter)
    typer.echo(json.dumps([m.model_dump(mode="json") for m in matches], indent=2))


# ---------------------------------------------------------------------------
# `chassis role` subcommands
# ---------------------------------------------------------------------------


def _try_daemon_request(
    ws: Workspace,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[bool, int, Any]:
    """Proxy a mutating CLI command to a live local Chassis daemon when reachable.

    Returns `(reached_daemon, status_code, parsed_payload)`. If no local Chassis daemon is
    listening on the configured host/port, returns `(False, 0, None)` for offline fallback.

    Auth must mirror `chassis.daemon.security`: an admin token always wins; the daemon
    token is only accepted when `require_local_auth` is set or the daemon is bound
    non-localhost, so open localhost setups send no Authorization header at all.
    """
    import httpx

    settings = ConfigStore(ws).load_settings()
    base = format_http_url(connect_host_for_bind(settings.daemon_host), settings.daemon_port)
    secrets = SecretsStore(ws)
    headers: dict[str, str] = {}
    if admin_token := secrets.get_secret("CHASSIS_ADMIN_TOKEN"):
        headers["Authorization"] = f"Bearer {admin_token}"
    elif settings.require_local_auth or settings.bind_mode != "localhost":
        if daemon_token := secrets.get_daemon_token():
            headers["Authorization"] = f"Bearer {daemon_token}"

    try:
        with httpx.Client(trust_env=False) as client:
            health = client.get(f"{base}/api/v1/health", headers=headers, timeout=0.75)
            if health.status_code != 200:
                return False, 0, None
            health_data = health.json()
            if not isinstance(health_data, dict) or "router_connected" not in health_data:
                return False, 0, None
            resp = client.request(
                method,
                f"{base}{path}",
                headers=headers,
                json=json_body,
                timeout=timeout,
            )
            try:
                payload = resp.json()
            except Exception:
                payload = {"detail": resp.text}
            return True, resp.status_code, payload
    except Exception:
        return False, 0, None


@bench_app.command("run")
def bench_run(
    config_id_arg: Annotated[str | None, typer.Argument(help="Config ID to benchmark")] = None,
    config_id_opt: Annotated[str | None, typer.Option("--config", "-c", help="Config ID to benchmark")] = None,
    mode: Annotated[str, typer.Option("--mode", help="target_ctx | speed_floor | probe")] = "target_ctx",
    profile: Annotated[str, typer.Option("--profile", help="quick | reasonable | exhaustive")] = "quick",
    sweep: Annotated[
        bool,
        typer.Option("--sweep", help="Run a full target_ctx tuning sweep (alias for --mode target_ctx)"),
    ] = False,
    speed_floor_tps: Annotated[
        float | None,
        typer.Option("--speed-floor-tps", help="Minimum decode tok/s threshold for speed_floor mode"),
    ] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Run a pause-isolated benchmark sweep or context probe for a configured config."""
    from chassis.bench.runner import BenchmarkRunner
    from chassis.router.client import RouterClient

    config_id = config_id_opt or config_id_arg
    if not config_id:
        typer.echo("Specify a config ID positionally or via --config <config_id>", err=True)
        raise typer.Exit(code=2)
    eff_mode = "target_ctx" if sweep else mode

    ws = Workspace(chassis_home)
    reached, status_code, payload = _try_daemon_request(
        ws,
        "POST",
        "/api/v1/benchmarks/runs",
        json_body={
            "config_id": config_id,
            "mode": eff_mode,
            "profile_name": profile,
            "speed_floor_tps": speed_floor_tps,
        },
        timeout=30.0,
    )
    if reached:
        if 200 <= status_code < 300:
            if isinstance(payload, dict):
                payload = {**payload, "proxied_via_daemon": True}
            typer.echo(json.dumps(payload, indent=2))
            return
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        typer.echo(f"Daemon rejected benchmark run ({status_code}): {detail}", err=True)
        raise typer.Exit(code=1)

    store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        typer.echo(f"Config {config_id!r} not found", err=True)
        raise typer.Exit(code=1)
    reg = build_registry(ws)
    art_reg = ArtifactRegistry(ws, store, engine_registry=reg)
    artifact = art_reg.get_artifact(cfg.artifact_id)
    if artifact is None:
        typer.echo(f"Artifact {cfg.artifact_id!r} not found for config {config_id!r}", err=True)
        raise typer.Exit(code=1)
    lock = store.load_upstream_lock()
    try:
        binary_path = ws.resolve_component_binary(lock, cfg.engine_component)
        adapter = reg.get(cfg.engine_component)
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    comp_lock = lock.components.get(cfg.engine_component)
    engine_ver = comp_lock.active_version if comp_lock and comp_lock.active_version else "local"

    from chassis.worker.supervisor import resolve_config_launch_assets

    template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
        cfg,
        artifact,
        config_store=store,
        template_registry=ChatTemplateRegistry(ws),
        lora_registry=LoraRegistry(ws),
    )
    if mmproj_path is not None and not artifact.mmproj_path:
        artifact = artifact.model_copy(update={"mmproj_path": str(mmproj_path)})

    router_info = RouterLifecycleManager(ws, settings).status()
    router_client: RouterClient | None = None
    if router_info.running:
        secrets = SecretsStore(ws)
        router_url = format_http_url(connect_host_for_bind(settings.router_host), settings.router_port)
        router_client = RouterClient(
            base_url=router_url,
            api_key_provider=lambda: secrets.get_secret('CHASSIS_ROUTER_API_KEY'),
            admin_token_provider=lambda: secrets.get_router_admin_token(),
        )

    async def _run() -> dict:
        async with Database(ws.db_path) as db:
            await db.migrate()
            runner = BenchmarkRunner(
                workspace=ws,
                db=db,
                config_store=store,
                recovery=RecoveryJournalManager(ws),
                router_client=router_client,
                registry=reg,
            )
            run_id = await runner.create_sweep_run(
                config=cfg,
                artifact=artifact,
                engine_version=engine_ver,
                mode=eff_mode,
                profile_name=profile,
                adapter=adapter,
                hw=hw,
                speed_floor_tps=speed_floor_tps,
            )
            return await runner.execute_run(
                run_id=run_id,
                config=cfg,
                artifact=artifact,
                adapter=adapter,
                binary_path=binary_path,
                hw=hw,
                template_path=template_path,
                lora_paths=lora_paths,
                pause_router=router_client is not None,
                log_path=ws.logs_dir / f'bench_{run_id}.log',
            )

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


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
    art_reg = ArtifactRegistry(ws, store, engine_registry=build_registry(ws))
    artifact_names_by_sha: dict[str, tuple[str, str]] = {}
    for a in art_reg.list_artifacts():
        entry = (a.name, a.quant or "unknown")
        if a.content_sha256:
            artifact_names_by_sha[a.content_sha256] = entry
        if a.sha256:
            artifact_names_by_sha[a.sha256] = entry
        artifact_names_by_sha[a.artifact_id] = entry

    async def _export() -> str:
        async with Database(ws.db_path) as db:
            await db.migrate()
            rows = await query_local_matrix_rows(
                db, hw, limit=limit, artifact_names_by_sha=artifact_names_by_sha
            )
        low = fmt.lower().strip()
        if low == "csv":
            return export_matrix_csv(rows)
        if low == "jsonl":
            return export_matrix_jsonl(rows)
        if low == "markdown":
            return export_matrix_markdown(rows)
        return export_matrix_tsv(rows)

    typer.echo(asyncio.run(_export()), nl=False)


def _load_bench_run_details(db_path: Path, run_id: str) -> dict[str, Any] | None:
    import sqlite3

    if not db_path.is_file():
        return None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        run_row = conn.execute("SELECT * FROM benchmark_runs WHERE run_id = ?", (run_id,)).fetchone()
        if run_row is None:
            return None
        trials: list[dict[str, Any]] = []
        for trow in conn.execute(
            "SELECT * FROM benchmark_trials WHERE run_id = ? ORDER BY seq, rowid", (run_id,)
        ):
            td = dict(trow)
            grows = [
                dict(g)
                for g in conn.execute(
                    "SELECT * FROM benchmark_gpu_metrics WHERE trial_id = ?", (td["trial_id"],)
                )
            ]
            td["gpu_metrics"] = grows
            td["peak_vram_mib"] = max((int(g.get("peak_vram_mib") or 0) for g in grows), default=None)
            trials.append(td)
        return {"run": dict(run_row), "trials": trials}
    finally:
        conn.close()


@bench_app.command("show")
def bench_show(
    run_id: Annotated[str, typer.Argument(help="Benchmark run ID (e.g. run-38fcfee22378)")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Inspect trial metrics, VRAM, and sanity status for a completed benchmark run."""
    ws = Workspace(chassis_home)
    details = _load_bench_run_details(ws.db_path, run_id)
    if details is None:
        _emit({"run_id": run_id, "error": f"Benchmark run {run_id!r} not found"}, as_json, f"Benchmark run {run_id!r} not found")
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps(details, indent=2, default=str))
        return
    run = details["run"]
    typer.echo(f"Run {run_id} | config={run.get("config_id")} | mode={run.get('mode')} | status={run.get('status')}")
    typer.echo(
        f"{'SEQ':<4} {'FILL':>8} {'DECODE':>9} {'ENG_DEC':>9} {'PREFILL':>9} {'TTFT_S':>8} {'TOK/W':>7} {'VRAM':>8} {'RSS':>7} {'SANITY':<6} {'STATUS'}"
    )
    typer.echo("-" * 100)
    def _fmt_num(val: Any, spec: str) -> str:
        return format(val, spec) if val is not None else "-"

    for t in details["trials"]:
        sanity_val = t.get("sanity_passed")
        sanity_str = "PASS" if sanity_val == 1 else ("FAIL" if sanity_val == 0 else "-")
        ttft_s = (t["client_ttft_ms"] / 1000.0) if t.get("client_ttft_ms") is not None else None
        typer.echo(
            f"{str(t.get('seq', '-')):<4} "
            f"{str(t.get('prompt_fill_tokens') or '-'):>8} "
            f"{_fmt_num(t.get('client_decode_tps'), '.2f'):>9} "
            f"{_fmt_num(t.get('engine_decode_tps'), '.2f'):>9} "
            f"{_fmt_num(t.get('client_effective_prefill_tps'), '.1f'):>9} "
            f"{_fmt_num(ttft_s, '.2f'):>8} "
            f"{_fmt_num(t.get('toks_per_watt'), '.3f'):>7} "
            f"{str(t.get('peak_vram_mib') if t.get('peak_vram_mib') is not None else '-'):>8} "
            f"{str(t.get('host_peak_rss_mib') if t.get('host_peak_rss_mib') is not None else '-'):>7} "
            f"{sanity_str:<6} "
            f"{t.get('status', '-')}"
        )


@bench_app.command("compare")
def bench_compare(
    run_a: Annotated[str, typer.Argument(help="Baseline run ID")],
    run_b: Annotated[str, typer.Argument(help="Candidate run ID")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compare two benchmark runs side by side, aligned by prompt fill tokens."""
    ws = Workspace(chassis_home)
    det_a = _load_bench_run_details(ws.db_path, run_a)
    det_b = _load_bench_run_details(ws.db_path, run_b)
    if det_a is None or det_b is None:
        missing = run_a if det_a is None else run_b
        _emit({"error": f"Benchmark run {missing!r} not found"}, as_json, f"Benchmark run {missing!r} not found")
        raise typer.Exit(code=1)

    by_fill_a = {t.get("prompt_fill_tokens") or t.get("seq"): t for t in det_a["trials"]}
    by_fill_b = {t.get("prompt_fill_tokens") or t.get("seq"): t for t in det_b["trials"]}
    all_keys = sorted(set(by_fill_a) | set(by_fill_b), key=lambda x: (x is None, x))

    comparisons: list[dict[str, Any]] = []
    for k in all_keys:
        ta = by_fill_a.get(k)
        tb = by_fill_b.get(k)
        dec_a = ta.get("client_decode_tps") if ta else None
        dec_b = tb.get("client_decode_tps") if tb else None
        pref_a = ta.get("client_effective_prefill_tps") if ta else None
        pref_b = tb.get("client_effective_prefill_tps") if tb else None
        vram_a = ta.get("peak_vram_mib") if ta else None
        vram_b = tb.get("peak_vram_mib") if tb else None
        dec_pct = round(((dec_b - dec_a) / dec_a) * 100.0, 1) if (dec_a and dec_b) else None
        pref_pct = round(((pref_b - pref_a) / pref_a) * 100.0, 1) if (pref_a and pref_b) else None
        vram_delta = (vram_b - vram_a) if (vram_a is not None and vram_b is not None) else None
        comparisons.append({
            "prompt_fill_tokens": k,
            "run_a": ta,
            "run_b": tb,
            "decode_delta_pct": dec_pct,
            "prefill_delta_pct": pref_pct,
            "vram_delta_mib": vram_delta,
        })

    if as_json:
        typer.echo(json.dumps({"run_a": det_a["run"], "run_b": det_b["run"], "comparisons": comparisons}, indent=2, default=str))
        return

    typer.echo(f"A: {run_a} ({det_a['run'].get('config_id')})  vs  B: {run_b} ({det_b['run'].get('config_id')})")
    typer.echo(
        f"{'FILL':>8} {'DEC_A':>8} {'DEC_B':>8} {'DEC_%':>8} {'PREF_A':>8} {'PREF_B':>8} {'VRAM_A':>8} {'VRAM_B':>8} {'SAN_A':>6} {'SAN_B':>6}"
    )
    typer.echo("-" * 92)
    def _fmt_num(val: Any, spec: str) -> str:
        return format(val, spec) if val is not None else "-"

    for row in comparisons:
        ta = row["run_a"] or {}
        tb = row["run_b"] or {}
        sa = "PASS" if ta.get("sanity_passed") == 1 else ("FAIL" if ta.get("sanity_passed") == 0 else "-")
        sb = "PASS" if tb.get("sanity_passed") == 1 else ("FAIL" if tb.get("sanity_passed") == 0 else "-")
        dec_pct_s = f"{row['decode_delta_pct']:+.1f}%" if row["decode_delta_pct"] is not None else "-"
        typer.echo(
            f"{str(row['prompt_fill_tokens'] or '-'):>8} "
            f"{_fmt_num(ta.get('client_decode_tps'), '.2f'):>8} "
            f"{_fmt_num(tb.get('client_decode_tps'), '.2f'):>8} "
            f"{dec_pct_s:>8} "
            f"{_fmt_num(ta.get('client_effective_prefill_tps'), '.1f'):>8} "
            f"{_fmt_num(tb.get('client_effective_prefill_tps'), '.1f'):>8} "
            f"{str(ta.get('peak_vram_mib') if ta.get('peak_vram_mib') is not None else '-'):>8} "
            f"{str(tb.get('peak_vram_mib') if tb.get('peak_vram_mib') is not None else '-'):>8} "
            f"{sa:>6} "
            f"{sb:>6}"
        )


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
    config_id: Annotated[str | None, typer.Option("--config", "-c", help="Optional config for engine canary")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Stage a candidate binary and run contract diffs + ephemeral canaries without touching live state."""
    from dataclasses import asdict

    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reached, status_code, payload = _try_daemon_request(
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
    hw = store.load_hardware() or probe_hardware(store.load_settings())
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
    """Atomically promote a staged version in upstream.lock.json (restarts llama-swap only if promoting llama-swap)."""
    ws = Workspace(chassis_home)
    reached, status_code, payload = _try_daemon_request(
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
    hw = store.load_hardware() or probe_hardware(store.load_settings())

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
    """Atomically revert a component to its pinned previous_version."""
    ws = Workspace(chassis_home)
    reached, status_code, payload = _try_daemon_request(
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
    hw = store.load_hardware() or probe_hardware(store.load_settings())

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


# ---------------------------------------------------------------------------
# `chassis engine` subcommands
# ---------------------------------------------------------------------------


@engine_app.command("list")
def engine_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON instead of a table")] = False,
) -> None:
    """List all resolved declarative inference engines and hardware match status."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    rows = [
        {
            "id": m.id,
            "tier": m.tier,
            "extends": m.extends,
            "default_on_match": m.default_on_match,
            "priority": m.priority,
            "formats": [a.format for a in m.accepts],
            "matches_hardware": reg.get(m.id).matches_hardware(hw),
        }
        for m in sorted(reg.list_manifests(), key=lambda x: (-x.priority, x.id))
    ]
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    header = f"{'ID':<28} {'TIER':<12} {'EXTENDS':<22} {'DEF':<5} {'PRIO':<5} {'FORMATS':<18} {'HW'}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for r in rows:
        ext = r["extends"] or "-"
        dfl = "yes" if r["default_on_match"] else "no"
        fmts = ",".join(r["formats"]) or "-"
        hw_ok = "yes" if r["matches_hardware"] else "no"
        typer.echo(
            f"{r['id']:<28} {r['tier']:<12} {ext:<22} {dfl:<5} {r['priority']:<5} {fmts:<18} {hw_ok}"
        )


@engine_app.command("show")
def engine_show(
    engine_id: Annotated[str, typer.Argument(help="Engine ID (e.g. llama.cpp:baseline)")],
    resolved: Annotated[bool, typer.Option("--resolved", help="Print resolved merged manifest")] = True,
    sources: Annotated[bool, typer.Option("--sources", help="Show ordered contributing manifest files")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON instead of YAML")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Show an engine manifest (resolved inheritance) and optional contributing source files."""
    ws = Workspace(chassis_home)
    reg = build_registry(ws)
    try:
        manifest = reg.get_manifest(engine_id)
        src_list = reg.get_sources(engine_id) if sources else []
    except KeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    data = manifest.model_dump(mode="json")
    if as_json:
        payload = {"manifest": data, "sources": src_list} if sources else data
        typer.echo(json.dumps(payload, indent=2))
        return

    if sources:
        typer.echo("# Sources (load order):")
        for src in src_list:
            typer.echo(f"#   - {src}")
    if resolved:
        typer.echo(yaml.safe_dump(data, sort_keys=False), nl=False)


@engine_app.command("schema")
def engine_schema(
    out: Annotated[Path | None, typer.Option("--out", help="Write JSON Schema to file path")] = None,
) -> None:
    """Export the JSON Schema for EngineManifest (for agent authoring and YAML LSP validation)."""
    rendered = json.dumps(export_engine_manifest_json_schema(), indent=2) + "\n"
    if out is not None:
        out_path = out.expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote engine manifest schema to {out_path}")
        return
    typer.echo(rendered, nl=False)


@engine_app.command("fork")
def engine_fork(
    parent_id: Annotated[str, typer.Argument(help="Parent engine ID to extend (e.g. llama.cpp:baseline)")],
    new_variant: Annotated[str, typer.Argument(help="New variant name (e.g. ik_llama) or full id")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    repo: Annotated[str | None, typer.Option("--repo", help="Optional upstream GitHub OWNER/REPO")] = None,
    display_name: Annotated[str | None, typer.Option("--display-name", help="Optional display name")] = None,
) -> None:
    """Scaffold a new engine fork YAML in CHASSIS_HOME/config/engines.d/<family>/<variant>.yaml."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reg = build_registry(ws)
    try:
        parent_manifest = reg.get_manifest(parent_id)
    except KeyError as exc:
        typer.echo(f"Parent engine {parent_id!r} not found", err=True)
        raise typer.Exit(code=1) from exc

    if ":" in new_variant:
        family, variant = new_variant.split(":", 1)
    else:
        family, variant = parent_manifest.family, new_variant
    family = family.strip()
    variant = variant.strip()
    try:
        family = validate_safe_segment(family, field_name="family", allow_dot_inside=True)
        variant = validate_safe_segment(variant, field_name="variant", allow_dot_inside=True)
        target_path = safe_resolve_under(
            ws.engines_dir, family, f"{variant}.yaml", allow_self=False
        )
    except ValueError as exc:
        typer.echo(f"Invalid engine fork name {new_variant!r}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    new_id = f"{family}:{variant}"
    if target_path.exists():
        typer.echo(f"Manifest already exists at {target_path}", err=True)
        raise typer.Exit(code=1)

    scaffold: dict[str, object] = {
        "schema_version": 1,
        "id": new_id,
        "extends": parent_manifest.id,
        "tier": "user",
        "default_on_match": False,
    }
    if display_name:
        scaffold["display_name"] = display_name
    if repo:
        scaffold["provisioning"] = {"repo": repo}

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(yaml.safe_dump(scaffold, sort_keys=False), encoding="utf-8")

    try:
        _bc, builtin_engines = load_builtin_raw_manifests()
        user_engines = load_user_raw_manifests(ws.engines_dir)
        manifests, _sources = resolve_engine_manifests(builtin_engines, user_engines)
        expr_errors = validate_manifest_expressions(manifests[new_id])
        if expr_errors:
            raise ManifestLoadError("; ".join(expr_errors))
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        typer.echo(f"Scaffold validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {"id": new_id, "extends": parent_manifest.id, "path": str(target_path)},
            indent=2,
        )
    )


@engine_app.command("validate")
def engine_validate(
    manifest_path: Annotated[Path, typer.Argument(help="Path to engine YAML manifest file")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Validate an engine YAML manifest against EngineManifest, extends resolution, and AST rules."""
    path = manifest_path.expanduser()
    if not path.is_file():
        typer.echo(f"Manifest file not found: {path}", err=True)
        raise typer.Exit(code=1)

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        typer.echo(f"Invalid YAML in {path}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not isinstance(raw, dict) or not raw.get("id"):
        typer.echo(f"Manifest {path} must be a YAML mapping with a non-empty 'id' field", err=True)
        raise typer.Exit(code=1)

    manifest_id = str(raw["id"])
    resolved_file = str(path.resolve())
    ws = Workspace(chassis_home)

    try:
        _bc, builtin_engines = load_builtin_raw_manifests()
        user_engines = load_user_raw_manifests(ws.engines_dir) if ws.engines_dir.exists() else {}
        # Replace existing entry if validating a file already inside engines.d/
        user_engines[manifest_id] = (raw, resolved_file)
        manifests, sources = resolve_engine_manifests(builtin_engines, user_engines)
    except ManifestLoadError as exc:
        typer.echo(f"Validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    manifest = manifests[manifest_id]
    expr_errors = validate_manifest_expressions(manifest)
    if expr_errors:
        typer.echo("Expression validation failed:", err=True)
        for err in expr_errors:
            typer.echo(f"  - {err}", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        json.dumps(
            {
                "valid": True,
                "id": manifest.id,
                "extends": manifest.extends,
                "sources": sources.get(manifest.id, [resolved_file]),
            },
            indent=2,
        )
    )


@engine_app.command("install")
def engine_install(
    engine_id: Annotated[str, typer.Argument(help="Engine or component ID to install/provision")],
    existing_binary: Annotated[Path | None, typer.Option("--existing-binary", help="Register existing binary path")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Provision an engine or component declaratively via EngineProvisioner."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    provisioner = EngineProvisioner(ws, store, reg)
    res = asyncio.run(
        provisioner.provision_component(
            engine_id,
            hw,
            existing_binary=str(existing_binary) if existing_binary is not None else None,
        )
    )
    typer.echo(json.dumps(asdict(res), indent=2))
    if res.status == "failed":
        raise typer.Exit(code=1)


@engine_app.command("doctor")
def engine_doctor(
    engine_id: Annotated[str, typer.Argument(help="Engine ID to diagnose")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run adapter.doctor() on the active binary for an engine."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    try:
        adapter = reg.get(engine_id)
    except KeyError as exc:
        if as_json:
            typer.echo(json.dumps({"engine_id": engine_id, "healthy": False, "error": str(exc)}, indent=2))
        else:
            typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    lock = store.load_upstream_lock()
    try:
        binary_path = ws.resolve_component_binary(lock, engine_id)
    except WorkspaceError as exc:
        if as_json:
            typer.echo(json.dumps({"engine_id": engine_id, "healthy": False, "error": str(exc)}, indent=2))
        else:
            typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    result = asyncio.run(adapter.doctor(binary_path, hw))
    typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    if not result.healthy:
        raise typer.Exit(code=1)


@engine_app.command("canary")
def engine_canary(
    engine_id: Annotated[str, typer.Argument(help="Engine ID to canary")],
    artifact_id: Annotated[str, typer.Option("--artifact", help="Model artifact ID for canary load")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Boot an ephemeral _worker canary using serving.startup_timeout_s, SSE, and 1s sanity gate."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    try:
        adapter = reg.get(engine_id)
        manifest = reg.get_manifest(engine_id)
    except KeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    artifact = ArtifactRegistry(ws, store, engine_registry=reg).get_artifact(artifact_id)
    if artifact is None:
        typer.echo(f"Artifact {artifact_id!r} not found", err=True)
        raise typer.Exit(code=1)

    lock = store.load_upstream_lock()
    try:
        binary_path = ws.resolve_component_binary(lock, engine_id)
    except WorkspaceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    gpus = (
        [
            ConfigGpuBinding(
                pool=hw.gpus[0].pool,
                pci_bus_id=hw.gpus[0].pci_bus_id,
                gpu_uuid=hw.gpus[0].gpu_uuid,
            )
        ]
        if hw.gpus
        else []
    )
    default_kv = manifest.memory.kv_default
    cfg = RunConfig(
        config_id=f"canary-{manifest.family}-{manifest.variant}",
        display_name=f"Canary {manifest.id}",
        artifact_id=artifact.artifact_id,
        engine_component=manifest.id,
        placement=ConfigPlacement(gpus=gpus),
        runtime=ConfigRuntime(
            n_ctx=2048,
            parallel=1,
            kv_quant=KvQuant(k=default_kv, v=default_kv),
        ),
    )
    report = asyncio.run(
        run_engine_canary(
            workspace=ws,
            config=cfg,
            artifact=artifact,
            adapter=adapter,
            candidate_binary=binary_path,
            hw=hw,
            recovery=RecoveryJournalManager(ws),
        )
    )
    typer.echo(json.dumps(asdict(report), indent=2))
    if not report.passed:
        raise typer.Exit(code=1)



# ---------------------------------------------------------------------------
# `chassis secrets` subcommands
# ---------------------------------------------------------------------------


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


@secrets_app.command("mint-router-key")
def secrets_mint_router_key(
    save_as_env: Annotated[bool, typer.Option("--save-as-env/--no-save-as-env")] = True,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Mint a router API key (raw value never echoed)."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    raw, hashed = SecretsStore(ws).add_router_api_key()
    if save_as_env:
        SecretsStore(ws).set_secret("CHASSIS_ROUTER_API_KEY", raw)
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


# --- Phase 3.2 atomic --json primitives ---
@hardware_app.command("probe")
def hardware_probe(save: Annotated[bool, typer.Option("--save")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    hw = probe_hardware(ConfigStore(ws).load_settings())
    if save:
        ConfigStore(ws).save_hardware(hw)
    _emit(hw.model_dump(mode="json"), as_json, f"Probed {len(hw.gpus)} GPU(s)")

@library_app.command("scan")
def library_scan(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    arts = reg.scan()
    _emit([a.model_dump(mode="json") for a in arts], as_json, f"Scanned {len(arts)} artifact(s)")


@library_app.command("list")
def library_list(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """List scanned model artifacts with their IDs, formats, quants, sizes, and paths."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    arts = reg.list_artifacts()
    if as_json:
        typer.echo(json.dumps([a.model_dump(mode="json") for a in arts], indent=2))
        return
    if not arts:
        typer.echo("No artifacts indexed. Run `chassis library scan` first.")
        return
    typer.echo(f"{'ARTIFACT_ID':<24} {'FORMAT':<12} {'QUANT':<12} {'SIZE_GB':>8}  {'PATH'}")
    typer.echo("-" * 96)
    for a in arts:
        size_gb = (a.size_bytes / (1024 ** 3)) if a.size_bytes else 0.0
        typer.echo(f"{a.artifact_id:<24} {a.format:<12} {(a.quant or '-'):<12} {size_gb:>8.2f}  {a.path}")

@library_app.command("starters")
def library_starters(fit: Annotated[bool, typer.Option("--fit")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.library.hf_downloader import load_starter_models
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    kw = {}
    if fit:
        hw = store.load_hardware() or probe_hardware(store.load_settings())
        if hw.gpus:
            kw["max_vram_mib"] = max(g.vram_usable_mib for g in hw.gpus)
        kw["max_ram_mib"] = hw.host_memory.ram_usable_mib or hw.host_memory.ram_total_mib
    models = load_starter_models(**kw)
    _emit(models, as_json, f"{len(models)} starter model(s)")

@library_app.command("download")
def library_download(repo: Annotated[str, typer.Argument()], file: Annotated[str | None, typer.Option("--file")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.library.hf_downloader import HuggingFaceClient
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    client = HuggingFaceClient(ws, SecretsStore(ws))
    async def _dl():
        return await client.download_snapshot(repo, include_patterns=[file] if file else None)
    try:
        dest, results = asyncio.run(_dl())
    except Exception as exc:
        _emit({"repo": repo, "file": file, "error": str(exc)}, as_json, f"Download failed: {exc}")
        raise typer.Exit(code=1) from exc
    _emit({"repo": repo, "file": file, "dest_dir": str(dest), "files": [{"filename": r.filename, "dest_path": str(r.dest_path), "size_bytes": r.size_bytes, "sha256": r.sha256} for r in results]}, as_json, f"Downloaded {len(results)} file(s) to {dest}")

@engine_app.command("catalog")
def engine_catalog(match_hardware: Annotated[bool, typer.Option("--match-hardware")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    from chassis.engines.manifest import parse_version_tuple

    rows = []
    for m in sorted(reg.list_manifests(), key=lambda x: (-x.priority, x.id)):
        matches = reg.get(m.id).matches_hardware(hw)
        if match_hardware and not matches:
            continue
        runtime_blockers: list[str] = []
        catalog_warnings: list[str] = []
        readiness = hw.runtime_readiness
        if any("cublas" in str(lib).lower() and "13" in str(lib) for lib in m.runtime_prereqs.required_libs) and readiness and not readiness.cublas_13_available:
            runtime_blockers.append("Missing CUDA 13 cuBLAS (libcublas.so.13)")
        if m.runtime_prereqs.cuda_min and hw.cuda_version:
            host_cuda = parse_version_tuple(hw.cuda_version)
            if host_cuda and tuple(host_cuda) < tuple(m.runtime_prereqs.cuda_min):
                runtime_blockers.append(f"Host CUDA {hw.cuda_version} below required CUDA {m.runtime_prereqs.cuda_min[0]}.{m.runtime_prereqs.cuda_min[1]}")
        strategy = m.provisioning.strategies[0].method if m.provisioning.strategies else None
        if strategy == "uv_venv" and readiness and not readiness.uv_available:
            runtime_blockers.append("uv not installed")
        if strategy == "git_cmake" and readiness and (not readiness.git_available or not readiness.cmake_available):
            catalog_warnings.append("Requires git and cmake to build from source")
        if strategy == "uv_venv":
            estimated_install_mb: int | None = 4500 if "vllm" in m.id else 1500
        elif strategy == "github_release":
            estimated_install_mb = 150
        elif strategy == "git_cmake":
            estimated_install_mb = 500
        else:
            estimated_install_mb = None
        rows.append({"id": m.id, "tier": m.tier, "extends": m.extends, "default_on_match": m.default_on_match, "priority": m.priority, "formats": [a.format for a in m.accepts], "matches_hardware": matches, "strategy": strategy, "estimated_install_mb": estimated_install_mb, "runtime_blockers": runtime_blockers, "warnings": catalog_warnings, "ready_to_install": bool(matches and not runtime_blockers)})
    _emit(rows, as_json, f"{len(rows)} engine(s)")

def _compile_and_promote_router(ws: Workspace, store: ConfigStore, settings: Any, *, allow_system_llama_swap: bool = False) -> tuple[bool, str | None, list[str]]:
    """Compile llama-swap.yaml and validate via `llama-swap -validate` when available."""
    import shutil as _sh

    from chassis.core.config_store import atomic_write_text
    from chassis.router.compiler import (
        compile_llama_swap_config,
        make_llama_swap_validator,
        stage_and_promote_router_config,
    )

    hw = store.load_hardware() or probe_hardware(settings)
    compiled = compile_llama_swap_config(
        workspace=ws, hw=hw, configs=store.list_configs(), roles=store.load_roles(), settings=settings
    )
    warnings: list[str] = []
    binary: Path | None = None
    try:
        binary = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
    except Exception:
        binary = None
    if binary is None and allow_system_llama_swap:
        w = _sh.which("llama-swap")
        if w:
            binary = Path(w)
            warnings.append(f"Using external system llama-swap on PATH: {binary} (--allow-system-llama-swap)")
    if binary and binary.is_file():
        stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=make_llama_swap_validator(binary))
        return True, None, warnings
    atomic_write_text(ws.llama_swap_yaml, compiled.yaml_text)
    if binary is None:
        return False, "llama-swap not provisioned in upstream.lock.json; run 'chassis engine install llama-swap'", warnings
    return False, None, warnings


def _resolve_gpu_bindings(hw: Any, gpu_selectors: list[str] | None) -> list[ConfigGpuBinding]:
    if not gpu_selectors:
        return [ConfigGpuBinding(pool=hw.gpus[0].pool, pci_bus_id=hw.gpus[0].pci_bus_id, gpu_uuid=hw.gpus[0].gpu_uuid)] if hw.gpus else []
    bindings: list[ConfigGpuBinding] = []
    seen: set[str] = set()
    for selector in gpu_selectors:
        match = next(
            (g for g in hw.gpus if selector.lower() in {g.pool.lower(), g.pci_bus_id.lower(), g.gpu_uuid.lower()}),
            None,
        )
        if match is None:
            available = ", ".join(g.pool for g in hw.gpus) or "none"
            raise ValueError(f"GPU {selector!r} not found; available GPUs: {available}")
        if match.gpu_uuid not in seen:
            seen.add(match.gpu_uuid)
            bindings.append(ConfigGpuBinding(pool=match.pool, pci_bus_id=match.pci_bus_id, gpu_uuid=match.gpu_uuid))
    return bindings


def _parse_kv_quant(
    kv_quant: str | None,
    kv_k: str | None,
    kv_v: str | None,
    *,
    default_k: str = "q8_0",
    default_v: str = "q8_0",
) -> tuple[str, str]:
    k, v = default_k, default_v
    if kv_quant:
        raw = kv_quant.strip()
        if ":" in raw:
            left, right = raw.split(":", 1)
            k = left.strip() or k
            v = right.strip() or v
        elif raw:
            k = raw
            v = raw
    if kv_k:
        k = kv_k.strip()
    if kv_v:
        v = kv_v.strip()
    return k, v


def _coerce_override_value(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "none"}:
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_key_value_items(items: list[str] | None, *, flag_name: str, coerce: bool = True) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid {flag_name} value {item!r}: expected KEY=VALUE")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid {flag_name} value {item!r}: key cannot be empty")
        parsed[key] = _coerce_override_value(raw_val) if coerce else raw_val
    return parsed


def _resolve_companion_path(raw: Path | None, *, flag_name: str) -> str | None:
    if raw is None:
        return None
    resolved = raw.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{flag_name} path does not exist or is not a file: {resolved}")
    return str(resolved)


"""Helpers for config/role mutations."""

def _unpin_roles(store: ConfigStore, config_id: str) -> list[str]:
    roles = store.load_roles()
    unpinned = roles.unpin_config(config_id)
    if unpinned:
        store.save_roles(roles)
    return unpinned

def _compile_quiet(ws: Workspace, store: ConfigStore, *, allow_system_llama_swap: bool = False) -> tuple[bool, str | None, list[str]]:
    try:
        return _compile_and_promote_router(ws, store, store.load_settings(), allow_system_llama_swap=allow_system_llama_swap)
    except Exception as exc:
        return False, str(exc), []

def _validate_config_id_collision(store: ConfigStore, config_id: str) -> str | None:
    if any(r.id == config_id for r in store.load_roles().roles):
        return f"Config ID {config_id!r} collides with an existing API role ID"
    return None

def _load_enabled_config(store: ConfigStore, config_id: str) -> RunConfig | None:
    cfg = store.load_config(config_id)
    if cfg is None or not cfg.enabled or cfg.status == "disabled":
        return None
    return cfg

def _pin_role(store: ConfigStore, role_id: str, config_id: str | None, *, label: str | None = None, color: str | None = None, desc: str | None = None) -> ApiRole:
    from chassis.core.config_store import ensure_role_tag_on_config
    from chassis.core.models import DEFAULT_ROLE_PALETTE

    roles = store.load_roles()
    existing = roles.get(role_id)
    if existing is None:
        default_color = DEFAULT_ROLE_PALETTE[len(roles.roles) % len(DEFAULT_ROLE_PALETTE)]
        role = ApiRole(id=role_id, label=label or role_id.replace("_", " ").replace("-", " ").title(), color=color or default_color, desc=desc or "", config_id=config_id)
    else:
        role = existing.model_copy(update={**({"label": label} if label is not None else {}), **({"color": color} if color is not None else {}), **({"desc": desc} if desc is not None else {}), "config_id": config_id})
    roles.upsert(role)
    store.save_roles(roles)
    ensure_role_tag_on_config(store, role.id, role.config_id)
    return role

def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    typer.echo("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    typer.echo("  ".join("-" * w for w in widths))
    for row in rows:
        typer.echo("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))

@config_app.command("create")
def config_create(
    config_id: Annotated[str, typer.Argument()],
    artifact: Annotated[str | None, typer.Option("--artifact")] = None,
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    parallel: Annotated[int, typer.Option("--parallel")] = 1,
    kv_quant: Annotated[str | None, typer.Option("--kv-quant", help="KV cache quant for both K and V (e.g. sjkvarn4) or K:V pair (e.g. q8_0:q4_0).")] = None,
    kv_k: Annotated[str | None, typer.Option("--kv-k", help="KV cache quant for K (overrides --kv-quant).")] = None,
    kv_v: Annotated[str | None, typer.Option("--kv-v", help="KV cache quant for V (overrides --kv-quant).")] = None,
    drafter: Annotated[Path | None, typer.Option("--drafter", help="Path to a speculative/DFlash draft model GGUF; enables drafter automatically.")] = None,
    mmproj: Annotated[Path | None, typer.Option("--mmproj", help="Path to a vision/multimodal projector file.")] = None,
    engine_override: Annotated[list[str] | None, typer.Option("--engine-override", "--override", help="Repeatable KEY=VALUE engine config override (e.g. spec_type=draft-dflash).")] = None,
    extra_arg: Annotated[list[str] | None, typer.Option("--extra-arg", help="Repeatable raw CLI argument passed to the engine.")] = None,
    extra_env: Annotated[list[str] | None, typer.Option("--extra-env", help="Repeatable KEY=VALUE environment variable for the worker.")] = None,
    offload_strategy: Annotated[str | None, typer.Option("--offload-strategy", help="Placement offload strategy (e.g. vram_only, moe_ram_offload).")] = None,
    reasoning_mode: Annotated[str | None, typer.Option("--reasoning-mode", help="Reasoning mode (off, on, auto).")] = None,
    sandbox: Annotated[str | None, typer.Option("--sandbox")] = None,
    gpu: Annotated[list[str] | None, typer.Option("--gpu")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Repeatable user-defined tag.")] = None,
    expose_in_api: Annotated[bool, typer.Option("--expose-in-api/--no-expose-in-api")] = False,
    power_profile: Annotated[str | None, typer.Option("--power-profile")] = None,
    role: Annotated[str | None, typer.Option("--role", help="Also pin this API role to the new config.")] = None,
    allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False,
    validate: Annotated[bool, typer.Option("--validate")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    from chassis.core.models import KvQuant as _KV
    ws = Workspace(chassis_home); ws.ensure_layout()
    store = ConfigStore(ws); settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    if (err := _validate_config_id_collision(store, config_id)):
        _emit({"config_id": config_id, "error": err}, as_json, err); raise typer.Exit(code=1)
    try:
        gpu_bindings = _resolve_gpu_bindings(hw, gpu)
        k_val, v_val = _parse_kv_quant(kv_quant, kv_k, kv_v)
        drafter_str = _resolve_companion_path(drafter, flag_name="--drafter")
        mmproj_str = _resolve_companion_path(mmproj, flag_name="--mmproj")
        overrides = _parse_key_value_items(engine_override, flag_name="--engine-override", coerce=True)
        env_map = _parse_key_value_items(extra_env, flag_name="--extra-env", coerce=False)
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    placement_kwargs: dict[str, Any] = {"gpus": gpu_bindings}
    if offload_strategy: placement_kwargs["offload_strategy"] = offload_strategy
    cfg_kwargs: dict[str, Any] = {
        "config_id": config_id, "display_name": display_name or config_id,
        "artifact_id": artifact or "unknown", "engine_component": engine or "llama.cpp:baseline",
        "sandbox_profile": sandbox or settings.sandbox_default,
        "tags": list(tag or []), "expose_in_api": expose_in_api, "power_profile": power_profile,
        "placement": ConfigPlacement(**placement_kwargs),
        "runtime": ConfigRuntime(n_ctx=n_ctx, parallel=parallel, kv_quant=_KV(k=k_val, v=v_val),
            enable_drafter=bool(drafter_str), drafter_path=drafter_str, mmproj_path=mmproj_str,
            extra_args=list(extra_arg or []), engine_config_overrides=overrides, extra_env=env_map),
    }
    if reasoning_mode: cfg_kwargs["reasoning_mode"] = reasoning_mode
    try: cfg = RunConfig(**cfg_kwargs)
    except Exception as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    path = store.save_config(cfg)
    if role: _pin_role(store, role, config_id)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "validated": False, "error": validation_error, "gpus": [b.model_dump(mode="json") for b in gpu_bindings], "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}"); raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "gpus": [b.model_dump(mode="json") for b in gpu_bindings], "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml), **({"role": role} if role else {})}, as_json, f"Config {config_id} created")

@config_app.command("configure")
def config_configure(
    config_id: Annotated[str, typer.Argument()],
    artifact: Annotated[str | None, typer.Option("--artifact")] = None,
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    n_ctx: Annotated[int | None, typer.Option("--n-ctx")] = None,
    parallel: Annotated[int | None, typer.Option("--parallel")] = None,
    kv_quant: Annotated[str | None, typer.Option("--kv-quant")] = None,
    kv_k: Annotated[str | None, typer.Option("--kv-k")] = None,
    kv_v: Annotated[str | None, typer.Option("--kv-v")] = None,
    drafter: Annotated[Path | None, typer.Option("--drafter")] = None,
    no_drafter: Annotated[bool, typer.Option("--no-drafter", help="Disable and clear drafter_path on this config.")] = False,
    mmproj: Annotated[Path | None, typer.Option("--mmproj")] = None,
    engine_override: Annotated[list[str] | None, typer.Option("--engine-override", "--override", help="Repeatable KEY=VALUE override (use KEY=null to remove).")] = None,
    extra_arg: Annotated[list[str] | None, typer.Option("--extra-arg", help="Replace extra_args with these repeatable raw CLI arguments.")] = None,
    extra_env: Annotated[list[str] | None, typer.Option("--extra-env", help="Repeatable KEY=VALUE worker env override.")] = None,
    offload_strategy: Annotated[str | None, typer.Option("--offload-strategy")] = None,
    reasoning_mode: Annotated[str | None, typer.Option("--reasoning-mode")] = None,
    sandbox: Annotated[str | None, typer.Option("--sandbox")] = None,
    gpu: Annotated[list[str] | None, typer.Option("--gpu")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Replace all tags with these repeatable values.")] = None,
    add_tag: Annotated[list[str] | None, typer.Option("--add-tag", help="Repeatable tag to add.")] = None,
    remove_tag: Annotated[list[str] | None, typer.Option("--remove-tag", help="Repeatable tag to remove.")] = None,
    expose_in_api: Annotated[bool | None, typer.Option("--expose-in-api/--no-expose-in-api")] = None,
    power_profile: Annotated[str | None, typer.Option("--power-profile")] = None,
    allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False,
    validate: Annotated[bool, typer.Option("--validate")] = False,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    from chassis.core.models import KvQuant as _KV
    ws = Workspace(chassis_home); ws.ensure_layout()
    store = ConfigStore(ws); settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found"); raise typer.Exit(code=1)
    try:
        if gpu is not None: cfg.placement.gpus = _resolve_gpu_bindings(hw, gpu)
        if offload_strategy is not None: cfg.placement.offload_strategy = offload_strategy  # type: ignore[assignment]
        if artifact is not None: cfg.artifact_id = artifact
        if engine is not None: cfg.engine_component = engine
        if display_name is not None: cfg.display_name = display_name
        if sandbox is not None: cfg.sandbox_profile = sandbox  # type: ignore[assignment]
        if reasoning_mode is not None: cfg.reasoning_mode = reasoning_mode  # type: ignore[assignment]
        if n_ctx is not None: cfg.runtime.n_ctx = n_ctx
        if parallel is not None: cfg.runtime.parallel = parallel
        if kv_quant is not None or kv_k is not None or kv_v is not None:
            k_val, v_val = _parse_kv_quant(kv_quant, kv_k, kv_v, default_k=cfg.runtime.kv_quant.k, default_v=cfg.runtime.kv_quant.v)
            cfg.runtime.kv_quant = _KV(k=k_val, v=v_val)
        if drafter is not None and no_drafter: raise ValueError("Cannot pass both --drafter and --no-drafter")
        if no_drafter: cfg.runtime.enable_drafter = False; cfg.runtime.drafter_path = None
        elif drafter is not None: cfg.runtime.drafter_path = _resolve_companion_path(drafter, flag_name="--drafter"); cfg.runtime.enable_drafter = True
        if mmproj is not None: cfg.runtime.mmproj_path = _resolve_companion_path(mmproj, flag_name="--mmproj")
        if engine_override is not None:
            for k, v in _parse_key_value_items(engine_override, flag_name="--engine-override", coerce=True).items():
                if v is None: cfg.runtime.engine_config_overrides.pop(k, None)
                else: cfg.runtime.engine_config_overrides[k] = v
        if extra_arg is not None: cfg.runtime.extra_args = list(extra_arg)
        if extra_env is not None: cfg.runtime.extra_env.update(_parse_key_value_items(extra_env, flag_name="--extra-env", coerce=False))
        if tag is not None: cfg.tags = list(tag)
        if add_tag:
            for tg in add_tag:
                if tg not in cfg.tags: cfg.tags.append(tg)
        if remove_tag: cfg.tags = [tg for tg in cfg.tags if tg not in set(remove_tag)]
        if expose_in_api is not None: cfg.expose_in_api = expose_in_api
        if power_profile is not None: cfg.power_profile = power_profile
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    path = store.save_config(cfg)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "runtime": cfg.runtime.model_dump(mode="json"), "validated": False, "error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}"); raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "artifact_id": cfg.artifact_id, "engine_component": cfg.engine_component, "runtime": cfg.runtime.model_dump(mode="json"), "placement": cfg.placement.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} configured")

@config_app.command("placement")
def config_placement(config_id: Annotated[str, typer.Argument()], gpu: Annotated[list[str], typer.Option("--gpu")] = ..., validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout()
    store = ConfigStore(ws); settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found"); raise typer.Exit(code=1)
    try: bindings = _resolve_gpu_bindings(hw, gpu)
    except ValueError as exc:
        _emit({"config_id": config_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    cfg.placement.gpus = bindings; path = store.save_config(cfg)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    if validate and not validated:
        _emit({"config_id": config_id, "path": str(path), "placement": cfg.placement.model_dump(mode="json"), "validated": False, "error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Validation failed: {validation_error}"); raise typer.Exit(code=1)
    _emit({"config_id": config_id, "path": str(path), "placement": cfg.placement.model_dump(mode="json"), "gpus": [b.model_dump(mode="json") for b in bindings], "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}, as_json, f"Config {config_id} placement updated")

@config_app.command("list")
def config_list(tag: Annotated[str | None, typer.Option("--tag", help="Filter by tag")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); store = ConfigStore(ws)
    configs = store.list_configs()
    if tag is not None: configs = [c for c in configs if tag in c.tags]
    if as_json:
        typer.echo(json.dumps([c.model_dump(mode="json") for c in configs], indent=2)); return
    if not configs:
        typer.echo("No configs configured."); return
    quant_by_id: dict[str, str] = {}
    try:
        for art in ArtifactRegistry(ws, store).list_artifacts(): quant_by_id[art.artifact_id] = art.quant or "-"
    except Exception: pass
    roles = store.load_roles()
    rows = []
    for c in configs:
        rows.append([c.config_id, c.engine_component, quant_by_id.get(c.artifact_id, "-"), ", ".join(b.pool for b in c.placement.gpus) or "-", str(c.runtime.n_ctx), ", ".join(c.tags) or "-", ", ".join(r.id for r in roles.roles_for_config(c.config_id)) or "-", "disabled" if not c.enabled else c.status])
    _print_table(["CONFIG_ID", "ENGINE", "QUANT", "GPUS", "CTX", "TAGS", "ROLES", "STATUS"], rows)

@config_app.command("show")
def config_show(config_id: Annotated[str, typer.Argument()], launch_spec: Annotated[bool, typer.Option("--launch-spec", help="Render resolved engine argv and env without starting a worker")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found"); raise typer.Exit(code=1)
    if not launch_spec:
        typer.echo(json.dumps(cfg.model_dump(mode="json"), indent=2)); return
    eng_reg = build_registry(ws); art_reg = ArtifactRegistry(ws, store, engine_registry=eng_reg)
    art = next((a for a in art_reg.list_artifacts() if a.artifact_id == cfg.artifact_id), None)
    if art is None:
        _emit({"config_id": config_id, "error": f"Artifact {cfg.artifact_id!r} not found in library"}, as_json, f"Artifact {cfg.artifact_id!r} not found"); raise typer.Exit(code=1)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    adapter = eng_reg.get(cfg.engine_component); lock = store.load_upstream_lock()
    bin_path = ws.resolve_component_binary(lock, cfg.engine_component)
    spec = adapter.build_launch_spec(config=cfg, artifact=art, binary_path=bin_path or Path(f"<{cfg.engine_component}-binary>"), hw=hw, port=18080, synth_dir=ws.run_dir / "preview", template_path=None, lora_paths={})
    typer.echo(json.dumps({"config_id": config_id, "engine_component": cfg.engine_component, "artifact_id": cfg.artifact_id, "artifact_path": art.path, "binary_path": str(bin_path) if bin_path else None, "argv": spec.argv, "env_overrides": spec.env_overrides, "synthesized_files": list(spec.synthesized_files.keys())}, indent=2))

@config_app.command("delete")
def config_delete(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    if not store.delete_config(config_id):
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found"); raise typer.Exit(code=1)
    unpinned = _unpin_roles(store, config_id)
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    _emit({"config_id": config_id, "deleted": True, "unpinned_roles": unpinned, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Config {config_id} deleted")
    if validate and not validated: raise typer.Exit(code=1)

def _config_set_enabled(config_id: str, enabled: bool, *, validate: bool, allow_system_llama_swap: bool, chassis_home: Path | None, as_json: bool) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": f"Config {config_id!r} not found"}, as_json, f"Config {config_id!r} not found"); raise typer.Exit(code=1)
    cfg.enabled = enabled
    if not enabled: cfg.status = "disabled"
    elif cfg.status == "disabled": cfg.status = "ready" if cfg.placement.calibrated_capacities_mib else "uncalibrated"
    store.save_config(cfg)
    unpinned = _unpin_roles(store, config_id) if not enabled else []
    validated, validation_error, warnings = _compile_quiet(ws, store, allow_system_llama_swap=allow_system_llama_swap)
    _emit({"config_id": config_id, "enabled": cfg.enabled, "status": cfg.status, "unpinned_roles": unpinned, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Config {config_id} {'enabled' if enabled else 'disabled'}")
    if validate and not validated: raise typer.Exit(code=1)

@config_app.command("enable")
def config_enable(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    _config_set_enabled(config_id, True, validate=validate, allow_system_llama_swap=allow_system_llama_swap, chassis_home=chassis_home, as_json=as_json)

@config_app.command("disable")
def config_disable(config_id: Annotated[str, typer.Argument()], validate: Annotated[bool, typer.Option("--validate")] = False, allow_system_llama_swap: Annotated[bool, typer.Option("--allow-system-llama-swap")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    _config_set_enabled(config_id, False, validate=validate, allow_system_llama_swap=allow_system_llama_swap, chassis_home=chassis_home, as_json=as_json)

@role_app.command("list")
def role_list(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); store = ConfigStore(ws); roles = store.load_roles()
    if as_json:
        typer.echo(json.dumps(roles.model_dump(mode="json"), indent=2)); return
    by_id = {c.config_id: c for c in store.list_configs()}
    rows = []
    for r in roles.roles:
        c = by_id.get(r.config_id) if r.config_id else None
        rows.append([r.id, r.label, r.config_id or "-", c.engine_component if c else "-", "unpinned" if not r.config_id else ("disabled" if c and not c.enabled else (c.status if c else "dangling"))])
    _print_table(["ROLE_ID", "LABEL", "CONFIG_ID", "ENGINE", "STATUS"], rows)

@role_app.command("create")
def role_create(role_id: Annotated[str, typer.Argument()], label: Annotated[str | None, typer.Option("--label")] = None, color: Annotated[str | None, typer.Option("--color")] = None, desc: Annotated[str | None, typer.Option("--desc")] = None, config: Annotated[str | None, typer.Option("--config")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    if store.load_roles().get(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} already exists"}, as_json, f"Role {role_id!r} already exists"); raise typer.Exit(code=1)
    if store.load_config(role_id):
        _emit({"role_id": role_id, "error": f"Role ID {role_id!r} collides with an existing config_id"}, as_json, f"Role ID {role_id!r} collides with an existing config_id"); raise typer.Exit(code=1)
    if config is not None and not _load_enabled_config(store, config):
        _emit({"role_id": role_id, "error": f"Config {config!r} does not exist or is disabled"}, as_json, f"Config {config!r} does not exist or is disabled"); raise typer.Exit(code=1)
    try: role = _pin_role(store, role_id, config, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Role {role_id} created")

@role_app.command("set")
def role_set(role_id: Annotated[str, typer.Argument()], config_id: Annotated[str, typer.Argument()], label: Annotated[str | None, typer.Option("--label")] = None, color: Annotated[str | None, typer.Option("--color")] = None, desc: Annotated[str | None, typer.Option("--desc")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    if store.load_config(role_id):
        _emit({"role_id": role_id, "error": f"Role ID {role_id!r} collides with an existing config_id"}, as_json, f"Role ID {role_id!r} collides with an existing config_id"); raise typer.Exit(code=1)
    if not _load_enabled_config(store, config_id):
        _emit({"role_id": role_id, "error": f"Config {config_id!r} does not exist or is disabled"}, as_json, f"Config {config_id!r} does not exist or is disabled"); raise typer.Exit(code=1)
    try: role = _pin_role(store, role_id, config_id, label=label, color=color, desc=desc)
    except Exception as exc:
        _emit({"role_id": role_id, "error": str(exc)}, as_json, str(exc)); raise typer.Exit(code=1) from exc
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "config_id": config_id, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"{role_id} -> {config_id}")

@role_app.command("unset")
def role_unset(role_id: Annotated[str, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    if not store.load_roles().get(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} not found"}, as_json, f"Role {role_id!r} not found"); raise typer.Exit(code=1)
    role = _pin_role(store, role_id, None)
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "config_id": None, "role": role.model_dump(mode="json"), "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"{role_id} unpinned")

@role_app.command("delete")
def role_delete(role_id: Annotated[str, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home); ws.ensure_layout(); store = ConfigStore(ws)
    roles = store.load_roles()
    if not roles.remove(role_id):
        _emit({"role_id": role_id, "error": f"Role {role_id!r} not found"}, as_json, f"Role {role_id!r} not found"); raise typer.Exit(code=1)
    store.save_roles(roles)
    validated, validation_error, warnings = _compile_quiet(ws, store)
    _emit({"role_id": role_id, "deleted": True, "validated": validated, "validation_error": validation_error, "warnings": warnings}, as_json, f"Role {role_id} deleted")

@app.command("migrate")
def migrate(reconcile_role: Annotated[list[str] | None, typer.Option("--reconcile-role", help="Repeatable OLD=NEW role alias reconciliation")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    from chassis.core.migration import migrate_workspace_v2
    ws = Workspace(chassis_home); ws.ensure_layout()
    aliases: dict[str, str] = {}
    for item in reconcile_role or []:
        if "=" not in item:
            _emit({"error": f"Invalid --reconcile-role {item!r}: expected OLD=NEW"}, as_json, f"Invalid --reconcile-role {item!r}: expected OLD=NEW"); raise typer.Exit(code=1)
        old, new = item.split("=", 1); aliases[old.strip()] = new.strip()
    report = migrate_workspace_v2(ws, reconcile_role_aliases=aliases or None)
    validated, validation_error, warnings = (None, None, [])
    if report.changed:
        validated, validation_error, warnings = _compile_quiet(ws, ConfigStore(ws))
    payload = {**asdict(report), "validated": validated, "validation_error": validation_error, "warnings": warnings, "llama_swap_yaml": str(ws.llama_swap_yaml)}
    _emit(payload, as_json, f"Migration {'completed' if report.changed else 'no changes'}: {len(report.migrated_configs)} config(s), {len(report.migrated_roles)} role(s)")


@security_app.command("configure")
def security_configure(sandbox: Annotated[str, typer.Option("--sandbox")] = "off", bind: Annotated[str, typer.Option("--bind")] = "localhost", require_local_auth: Annotated[bool, typer.Option("--require-local-auth/--no-require-local-auth")] = False, admin_token: Annotated[bool | None, typer.Option("--admin-token/--no-admin-token", help="Enable/generate or disable/clear optional CHASSIS_ADMIN_TOKEN")] = None, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    s = store.load_settings()
    s.sandbox_default = "linux_bwrap_offline" if sandbox.lower() in {"on", "true", "bwrap", "linux_bwrap_offline"} else "direct"
    b = bind.lower()
    if b in {"localhost", "127.0.0.1", "::1"}:
        s.daemon_host = "127.0.0.1"
        s.lan_enabled = False
        s.tailscale_enabled = False
    elif b in {"lan", "0.0.0.0", "non-localhost", "non_localhost"}:
        s.daemon_host = "0.0.0.0"
        s.lan_enabled = True
        s.tailscale_enabled = False
    elif b in {"tailscale", "tailscale-serve"}:
        s.daemon_host = "127.0.0.1"
        s.lan_enabled = False
        s.tailscale_enabled = True
    else:
        s.daemon_host = bind
    s.require_local_auth = require_local_auth
    store.save_settings(s)
    secrets = SecretsStore(ws)
    if admin_token is True and not secrets.get_secret("CHASSIS_ADMIN_TOKEN"):
        from chassis.core.secrets import generate_api_key

        secrets.set_secret("CHASSIS_ADMIN_TOKEN", generate_api_key("chs_admin"))
    elif admin_token is False:
        secrets.delete_secret("CHASSIS_ADMIN_TOKEN")
    _emit({"sandbox": s.sandbox_default, "bind": b, "daemon_host": s.daemon_host, "require_local_auth": s.require_local_auth, "lan_enabled": s.lan_enabled, "tailscale_enabled": s.tailscale_enabled, "admin_token_configured": bool(SecretsStore(ws).get_secret("CHASSIS_ADMIN_TOKEN"))}, as_json, "Security configured")

@bench_app.command("quick")
def bench_quick(config_id: Annotated[str, typer.Option("--config", "-c")], calibrate: Annotated[bool, typer.Option("--calibrate")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": "config not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    reg = build_registry(ws)
    art_reg = ArtifactRegistry(ws, store, engine_registry=reg)
    artifact = art_reg.get_artifact(cfg.artifact_id)
    binary_path: Path | None = None
    with contextlib.suppress(Exception):
        binary_path = ws.resolve_component_binary(store.load_upstream_lock(), cfg.engine_component)
    if binary_path is not None and binary_path.is_file() and artifact is not None:
        from chassis.bench.runner import BenchmarkRunner
        from chassis.router.client import RouterClient
        from chassis.worker.supervisor import resolve_config_launch_assets

        adapter = reg.get(cfg.engine_component)
        lock = store.load_upstream_lock()
        comp_lock = lock.components.get(cfg.engine_component)
        engine_ver = (comp_lock.active_version if comp_lock else None) or "local"
        template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
            cfg, artifact, config_store=store, template_registry=ChatTemplateRegistry(ws), lora_registry=LoraRegistry(ws)
        )
        if mmproj_path is not None and not artifact.mmproj_path:
            artifact = artifact.model_copy(update={"mmproj_path": str(mmproj_path)})
        router_client: RouterClient | None = None
        if RouterLifecycleManager(ws, settings).status().running:
            secrets = SecretsStore(ws)
            router_url = format_http_url(connect_host_for_bind(settings.router_host), settings.router_port)
            router_client = RouterClient(
                base_url=router_url,
                api_key_provider=lambda: secrets.get_secret("CHASSIS_ROUTER_API_KEY"),
                admin_token_provider=lambda: secrets.get_router_admin_token(),
            )
        async def _run_quick() -> dict[str, Any]:
            async with Database(ws.db_path) as db:
                await db.migrate()
                runner_svc = BenchmarkRunner(workspace=ws, db=db, config_store=store, recovery=RecoveryJournalManager(ws), router_client=router_client, registry=reg)
                run_id = await runner_svc.create_sweep_run(config=cfg, artifact=artifact, engine_version=engine_ver, mode="calibrate" if calibrate else "target_ctx", profile_name="quick", adapter=adapter, hw=hw)
                log_path = (ws.logs_dir / f"bench_{run_id}.log") if as_json else None
                return await runner_svc.execute_run(run_id=run_id, config=cfg, artifact=artifact, adapter=adapter, binary_path=binary_path, hw=hw, template_path=template_path, lora_paths=lora_paths, pause_router=router_client is not None, log_path=log_path)
        result = asyncio.run(_run_quick())
        updated_cfg = store.load_config(config_id) or cfg
        payload: dict[str, Any] = {
            "config_id": config_id,
            "mode": "quick",
            "executed": True,
            "calibrate": calibrate,
            "calibrated": bool(calibrate and updated_cfg.placement.calibrated_capacities_mib),
            "status": result.get("status", "completed"),
            "run_id": result.get("run_id"),
            "summary": result.get("summary"),
            "calibrated_capacities_mib": updated_cfg.placement.calibrated_capacities_mib,
            "warnings": result.get("warnings", []),
        }
        if as_json and result.get("run_id"):
            payload["log_path"] = str(ws.logs_dir / f"bench_{result.get('run_id')}.log")
        _emit(payload, as_json, f"Quick bench for {config_id}: {payload['status']}")
        if payload["status"] == "failed":
            raise typer.Exit(code=1)
        return
    _emit(
        {
            "config_id": config_id,
            "mode": "quick",
            "executed": False,
            "calibrate": calibrate,
            "calibrated": False,
            "status": "analytical_only",
            "reason": "engine binary or artifact not provisioned",
            "calibrated_capacities_mib": cfg.placement.calibrated_capacities_mib,
            "warnings": ["Engine binary or artifact not provisioned; ran analytical fallback only"],
            "analytical_fallback": True,
        },
        as_json,
        f"Quick bench for {config_id} (analytical fallback: engine binary or artifact not provisioned)",
    )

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
            hw = store.load_hardware() or probe_hardware(settings)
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
            hw = store.load_hardware() or probe_hardware(settings)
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

_roots_app = typer.Typer(help="Manage external model roots.", no_args_is_help=True)

@_roots_app.command("add")
def roots_add(directory: Annotated[Path, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    try:
        roots = reg.add_external_root(directory)
    except Exception as exc:
        _emit({"error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    _emit({"added": str(Path(directory).expanduser().resolve()), "roots": roots}, as_json, f"Added root {directory}")

@_roots_app.command("list")
def roots_list(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    _emit(reg.list_roots(), as_json, "Roots listed")

@_roots_app.command("remove")
def roots_remove(directory: Annotated[Path, typer.Argument()], chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    try:
        roots = reg.remove_external_root(directory)
    except Exception as exc:
        _emit({"error": str(exc)}, as_json, str(exc))
        raise typer.Exit(code=1) from exc
    _emit({"removed": str(Path(directory).expanduser().resolve()), "roots": roots}, as_json, f"Removed root {directory}")

library_app.add_typer(_roots_app, name="roots")

register_worker_commands(app)


if __name__ == "__main__":
    app()
