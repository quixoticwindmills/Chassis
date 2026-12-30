"""Bench command group."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from chassis.bench.matrix import (
    export_matrix_csv,
    export_matrix_jsonl,
    export_matrix_markdown,
    export_matrix_tsv,
    query_local_matrix_rows,
)
from chassis.cli.common import _emit
from chassis.core.config_store import ConfigStore
from chassis.core.network import connect_host_for_bind, format_http_url
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.router.lifecycle import RouterLifecycleManager

bench_app = typer.Typer(help="Run pause-isolated benchmarks and export Performance Matrix sheets.", no_args_is_help=True)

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
    import chassis.cli.main as _cli_main
    """Run a pause-isolated benchmark sweep or context probe for a configured config."""
    from chassis.bench.runner import BenchmarkRunner
    from chassis.router.client import RouterClient

    config_id = config_id_opt or config_id_arg
    if not config_id:
        typer.echo("Specify a config ID positionally or via --config <config_id>", err=True)
        raise typer.Exit(code=2)
    eff_mode = "target_ctx" if sweep else mode

    ws = Workspace(chassis_home)
    reached, status_code, payload = _cli_main._try_daemon_request(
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
    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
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
    import chassis.cli.main as _cli_main
    """Export privacy-scrubbed Performance Matrix rows for sharing or spreadsheets."""
    ws = Workspace(chassis_home)
    store = ConfigStore(ws)
    hw = store.load_hardware() or _cli_main.probe_hardware(store.load_settings())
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


@bench_app.command("quick")
def bench_quick(config_id: Annotated[str, typer.Option("--config", "-c")], calibrate: Annotated[bool, typer.Option("--calibrate")] = False, chassis_home: Annotated[Path | None, typer.Option("--chassis-home")] = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    import chassis.cli.main as _cli_main
    ws = Workspace(chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    cfg = store.load_config(config_id)
    if cfg is None:
        _emit({"config_id": config_id, "error": "config not found"}, as_json, f"Config {config_id!r} not found")
        raise typer.Exit(code=1)
    settings = store.load_settings()
    hw = store.load_hardware() or _cli_main.probe_hardware(settings)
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

