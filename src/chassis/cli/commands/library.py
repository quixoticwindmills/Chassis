"""Library, template, and LoRA command groups."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from chassis.cli.common import _emit
from chassis.core.config_store import ConfigStore
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry, validate_template_dialect

template_app = typer.Typer(help="Manage versioned .jinja chat templates.", no_args_is_help=True)
lora_app = typer.Typer(help="Manage typed GGUF/PEFT LoRA adapters.", no_args_is_help=True)
library_app = typer.Typer(help="Manage model library roots, scans, starters and downloads.", no_args_is_help=True)

@template_app.command("list")
def template_list(
    family_id: Annotated[str | None, typer.Option("--family-id", help="Filter templates by model family ID.")] = None,
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """List registered chat templates."""
    reg = ChatTemplateRegistry(Workspace(chassis_home))
    records = reg.list_templates(family_id=family_id)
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
    family_id: Annotated[str | None, typer.Option("--family-id", help="Associate this template with a model family ID.")] = None,
    filename: Annotated[str, typer.Option("--filename")] = "chat_template.jinja",
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
) -> None:
    """Import and validate a chat template from a local file or Hugging Face repo."""
    ws = Workspace(chassis_home)
    reg = ChatTemplateRegistry(ws)
    path = Path(source).expanduser()
    if path.is_file():
        rec = reg.import_local(path, template_id=template_id, family_id=family_id)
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
                    family_id=family_id,
                    hf_token=hf_token,
                    proxy_url=proxy_url,
                )
            finally:
                await watchdog.stop()

        rec = asyncio.run(_fetch())
    typer.echo(json.dumps(rec.model_dump(mode="json"), indent=2))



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
    import chassis.cli.main as _cli_main
    from chassis.library.hf_downloader import load_starter_models
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    kw = {}
    if fit:
        hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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


roots_app = typer.Typer(help="Manage external model roots.", no_args_is_help=True)

@roots_app.command("add")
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

@roots_app.command("list")
def roots_list(chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    ws = Workspace(chassis_home)
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    _emit(reg.list_roots(), as_json, "Roots listed")

@roots_app.command("remove")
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


library_app.add_typer(roots_app, name="roots")
