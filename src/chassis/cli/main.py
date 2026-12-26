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
    KvQuant,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
)
from chassis.core.network import connect_host_for_bind, format_http_url
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace, WorkspaceError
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
role_app = typer.Typer(help="Inspect and switch RoleAliases & Rig Operating Modes.", no_args_is_help=True)
bench_app = typer.Typer(help="Run pause-isolated benchmarks and export Performance Matrix sheets.", no_args_is_help=True)
power_app = typer.Typer(help="Inspect GPU power bounds and opt-in Linux power helper.", no_args_is_help=True)
update_app = typer.Typer(help="Stage, assess, promote, and roll back upstream engines and llama-swap.", no_args_is_help=True)
plugin_app = typer.Typer(help="Manage tab-based plugins (Chariot, Canary, ComfyUI, third-party).", no_args_is_help=True)
engine_app = typer.Typer(help="Manage declarative inference engine manifests, forks, and provisioning.", no_args_is_help=True)

app.add_typer(template_app, name="template")
app.add_typer(lora_app, name="lora")
app.add_typer(role_app, name="role")
app.add_typer(bench_app, name="bench")
app.add_typer(power_app, name="power")
app.add_typer(update_app, name="update")
app.add_typer(plugin_app, name="plugin")
app.add_typer(engine_app, name="engine")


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
    provision: Annotated[
        bool,
        typer.Option("--provision", help="Provision selected local engine binaries during headless/plain init"),
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="YAML config file for headless init")] = None,
) -> None:
    """Run the guided hardware-adaptive Chassis setup wizard."""
    if non_interactive:
        summary = run_non_interactive_wizard(
            config, chassis_home=chassis_home, provision_local=provision
        )
        typer.echo(json.dumps(summary.model_dump(mode="json"), indent=2))
        return

    initial_cfg = load_wizard_config_yaml(config) if config is not None else WizardConfig()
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
    connect_host = connect_host_for_bind(bind_host)
    url = format_http_url(connect_host, bind_port)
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


@role_app.command("list")
def role_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Show configured RoleAliases and Rig Operating Modes."""
    roles = ConfigStore(Workspace(chassis_home)).load_roles()
    typer.echo(json.dumps(roles.model_dump(mode="json"), indent=2))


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
    """
    import httpx

    settings = ConfigStore(ws).load_settings()
    base = format_http_url(connect_host_for_bind(settings.daemon_host), settings.daemon_port)
    headers: dict[str, str] = {}
    admin_token = SecretsStore(ws).get_secret("CHASSIS_ADMIN_TOKEN")
    if admin_token:
        headers["Authorization"] = f"Bearer {admin_token}"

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


@role_app.command("mode")
def role_mode(
    mode_id: Annotated[str, typer.Argument(help="Rig operating mode ID to activate")],
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Activate a Rig Operating Mode (proxied via live daemon when running, offline fallback otherwise)."""
    ws = Workspace(chassis_home)
    reached, status_code, payload = _try_daemon_request(
        ws, "POST", f"/api/v1/modes/{_url_quote(mode_id, safe='')}/activate"
    )
    if reached:
        if 200 <= status_code < 300:
            typer.echo(json.dumps(payload, indent=2))
            return
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        typer.echo(f"Daemon rejected mode switch ({status_code}): {detail}", err=True)
        raise typer.Exit(code=1)

    store = ConfigStore(ws)
    roles = store.load_roles()
    if mode_id not in roles.modes:
        typer.echo(f"Mode {mode_id!r} not found in roles.yaml", err=True)
        raise typer.Exit(code=1)
    roles.active_mode = mode_id
    store.save_roles(roles)
    typer.echo(f"Active mode set to {mode_id} (offline; daemon not running)")


# ---------------------------------------------------------------------------
# `chassis bench` & `chassis power` subcommands
# ---------------------------------------------------------------------------


@bench_app.command("run")
def bench_run(
    slot_id_arg: Annotated[str | None, typer.Argument(help="Slot ID to benchmark")] = None,
    slot_id_opt: Annotated[str | None, typer.Option("--slot", "-s", help="Slot ID to benchmark")] = None,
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
    """Run a pause-isolated benchmark sweep or context probe for a configured slot."""
    from chassis.bench.runner import BenchmarkRunner
    from chassis.router.client import RouterClient

    slot_id = slot_id_opt or slot_id_arg
    if not slot_id:
        typer.echo("Specify a slot ID positionally or via --slot <slot_id>", err=True)
        raise typer.Exit(code=2)
    eff_mode = "target_ctx" if sweep else mode

    ws = Workspace(chassis_home)
    reached, status_code, payload = _try_daemon_request(
        ws,
        "POST",
        "/api/v1/benchmarks/runs",
        json_body={
            "slot_id": slot_id,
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
    slot = store.load_slot(slot_id)
    if slot is None:
        typer.echo(f"Slot {slot_id!r} not found", err=True)
        raise typer.Exit(code=1)
    reg = build_registry(ws)
    art_reg = ArtifactRegistry(ws, store, engine_registry=reg)
    artifact = art_reg.get_artifact(slot.artifact_id)
    if artifact is None:
        typer.echo(f"Artifact {slot.artifact_id!r} not found for slot {slot_id!r}", err=True)
        raise typer.Exit(code=1)
    lock = store.load_upstream_lock()
    try:
        binary_path = ws.resolve_component_binary(lock, slot.engine_component)
        adapter = reg.get(slot.engine_component)
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    settings = store.load_settings()
    hw = store.load_hardware() or probe_hardware(settings)
    comp_lock = lock.components.get(slot.engine_component)
    engine_ver = comp_lock.active_version if comp_lock and comp_lock.active_version else "local"

    from chassis.worker.supervisor import resolve_slot_launch_assets

    template_path, lora_paths, mmproj_path = resolve_slot_launch_assets(
        slot,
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
        router_url = format_http_url(connect_host_for_bind(settings.router_host), settings.router_port)
        router_client = RouterClient(router_url)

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
                slot=slot,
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
                slot=slot,
                artifact=artifact,
                adapter=adapter,
                binary_path=binary_path,
                hw=hw,
                template_path=template_path,
                lora_paths=lora_paths,
                pause_router=router_client is not None,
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
    reached, status_code, payload = _try_daemon_request(
        ws,
        "POST",
        f"/api/v1/updates/{_url_quote(component, safe='')}/assess",
        json_body={
            "candidate_version": version,
            "source": source,
            "binary_relpath": binary_relpath,
            "expected_sha256": expected_sha256,
            "canary_slot_id": slot_id,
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
            slot = store.load_slot(slot_id) if slot_id else None
            art = (
                ArtifactRegistry(ws, store, engine_registry=reg).get_artifact(slot.artifact_id)
                if slot
                else None
            )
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
) -> None:
    """Run adapter.doctor() on the active binary for an engine."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or probe_hardware(store.load_settings())
    reg = build_registry(ws)
    try:
        adapter = reg.get(engine_id)
    except KeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    lock = store.load_upstream_lock()
    try:
        binary_path = ws.resolve_component_binary(lock, engine_id)
    except WorkspaceError as exc:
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
            SlotGpuBinding(
                pool=hw.gpus[0].pool,
                pci_bus_id=hw.gpus[0].pci_bus_id,
                gpu_uuid=hw.gpus[0].gpu_uuid,
            )
        ]
        if hw.gpus
        else []
    )
    default_kv = manifest.memory.kv_default
    slot = SlotConfig(
        slot_id=f"canary-{manifest.family}-{manifest.variant}",
        display_name=f"Canary {manifest.id}",
        artifact_id=artifact.artifact_id,
        engine_component=manifest.id,
        placement=SlotPlacement(gpus=gpus),
        runtime=SlotRuntime(
            n_ctx=2048,
            parallel=1,
            kv_quant=KvQuant(k=default_kv, v=default_kv),
        ),
    )
    report = asyncio.run(
        run_engine_canary(
            workspace=ws,
            slot=slot,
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


register_worker_commands(app)


if __name__ == "__main__":
    app()
