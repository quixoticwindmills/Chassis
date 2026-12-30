"""Engine command group."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
import yaml

from chassis.cli.common import _emit
from chassis.core.config_store import ConfigStore
from chassis.core.models import ConfigGpuBinding, ConfigPlacement, ConfigRuntime, KvQuant, RunConfig
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace, WorkspaceError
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
from chassis.library.artifacts import ArtifactRegistry

engine_app = typer.Typer(help="Manage declarative inference engine manifests, forks, and provisioning.", no_args_is_help=True)

@engine_app.command("list")
def engine_list(
    chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON instead of a table")] = False,
) -> None:
    import chassis.cli.main as _cli_main
    """List all resolved declarative inference engines and hardware match status."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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
    import chassis.cli.main as _cli_main
    """Provision an engine or component declaratively via EngineProvisioner."""
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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
    import chassis.cli.main as _cli_main
    """Run adapter.doctor() on the active binary for an engine."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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
    import chassis.cli.main as _cli_main
    """Boot an ephemeral _worker canary using serving.startup_timeout_s, SSE, and 1s sanity gate."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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
        _cli_main.run_engine_canary(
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


@engine_app.command("catalog")
def engine_catalog(match_hardware: Annotated[bool, typer.Option("--match-hardware")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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
