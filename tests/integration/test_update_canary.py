"""Integration tests for staged engine & llama-swap update assessment, promotion, and rollback."""

from __future__ import annotations

import shutil
import stat
import sys
import tarfile
from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    KvQuant,
    RunConfig,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.engines.registry import build_default_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import inspect_gguf_artifact
from chassis.updates.manager import UpdateManager
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

FAKE_ENGINE_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_engine_server.py"
FAKE_SWAP_SCRIPT = Path(__file__).resolve().parents[1] / "fakes" / "fake_llama_swap.py"


def _package_tarball(tmp_path: Path, name: str, script: Path, bin_relpath: str) -> Path:
    stage = tmp_path / f"src_{name}"
    stage.mkdir(parents=True, exist_ok=True)
    bin_path = stage / bin_relpath
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bundled = bin_path.parent / script.name
    shutil.copy2(script, bundled)
    bin_path.write_text(
        f"#!{sys.executable}\n"
        f"import runpy, sys\n"
        f"from pathlib import Path\n"
        f"target = str(Path(__file__).resolve().parent / {script.name!r})\n"
        f"sys.argv[0] = target\n"
        f"runpy.run_path(target, run_name='__main__')\n",
        encoding="utf-8",
    )
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    tar_path = tmp_path / f"{name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for item in stage.rglob("*"):
            tf.add(item, arcname=item.relative_to(stage))
    return tar_path


@pytest.mark.asyncio
async def test_engine_and_router_update_assess_promote_and_rollback(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)

    gguf = write_synthetic_gguf(tmp_path / "model.gguf", {"general.architecture": "llama"})
    artifact = inspect_gguf_artifact(gguf)
    config = RunConfig(
        config_id="canary-config",
        status="ready",
        artifact_id=artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[
                ConfigGpuBinding(
                    pool="gpu0",
                    pci_bus_id=hw.gpus[0].pci_bus_id,
                    gpu_uuid=hw.gpus[0].gpu_uuid,
                )
            ],
            calibrated_capacities_mib={"gpu0": 16000},
        ),
        runtime=ConfigRuntime(n_ctx=4096, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
    )
    store.save_config(config)

    engine_v1_tar = _package_tarball(tmp_path, "llama_v1", FAKE_ENGINE_SCRIPT, "bin/llama-server")
    engine_v2_tar = _package_tarball(tmp_path, "llama_v2", FAKE_ENGINE_SCRIPT, "bin/llama-server")
    swap_v284_tar = _package_tarball(tmp_path, "swap_v284", FAKE_SWAP_SCRIPT, "llama-swap")

    async with Database(ws.db_path) as db:
        await db.migrate()
        mgr = UpdateManager(
            workspace=ws,
            config_store=store,
            db=db,
            recovery=RecoveryJournalManager(ws),
            registry=build_default_registry(),
            nvml_backend=nvml,
        )

        # 1. Assess & promote llama-swap v284 via real ephemeral staged router canary!
        swap_report = await mgr.assess(
            component="llama-swap",
            candidate_version="v284",
            source=swap_v284_tar,
            binary_relpath="llama-swap",
            hw=hw,
        )
        assert swap_report.verdict == "pass"
        assert swap_report.canary is not None
        assert swap_report.canary["passed"] is True
        assert Path(swap_report.report_json_path or "").is_file()
        assert Path(swap_report.report_md_path or "").is_file()
        # Assessment MUST NOT mutate upstream.lock.json!
        assert "llama-swap" not in store.load_upstream_lock().components

        promo_swap = await mgr.promote(
            component="llama-swap",
            version="v284",
            hw=hw,
            config_validator=validate_llama_swap_yaml,
            restart_router_if_needed=False,
        )
        assert promo_swap["active_version"] == "v284"

        # 2. Assess & promote llama.cpp:baseline v1, then v2 with full engine canary!
        rep_v1 = await mgr.assess(
            component="llama.cpp:baseline",
            candidate_version="b5000",
            source=engine_v1_tar,
            binary_relpath="bin/llama-server",
            hw=hw,
            canary_config=config,
            canary_artifact=artifact,
            required_flags={"--port", "--jinja", "--parallel"},
        )
        assert rep_v1.verdict == "pass"
        assert rep_v1.canary is not None
        check_names = {c["name"] for c in rep_v1.canary["checks"]}
        assert {
            "health_endpoint",
            "openai_sse_stream",
            "anthropic_messages_sse",
            "prefix_cache_restore",
            "output_sanity_gate",
        }.issubset(check_names)

        await mgr.promote(
            component="llama.cpp:baseline",
            version="b5000",
            hw=hw,
            config_validator=validate_llama_swap_yaml,
        )

        rep_v2 = await mgr.assess(
            component="llama.cpp:baseline",
            candidate_version="b5100",
            source=engine_v2_tar,
            binary_relpath="bin/llama-server",
            hw=hw,
            canary_config=config,
            canary_artifact=artifact,
            required_flags={"--port", "--jinja"},
        )
        assert rep_v2.verdict == "pass"
        promo_v2 = await mgr.promote(
            component="llama.cpp:baseline",
            version="b5100",
            hw=hw,
            config_validator=validate_llama_swap_yaml,
        )
        assert promo_v2["active_version"] == "b5100"
        assert promo_v2["previous_version"] == "b5000"
        assert promo_v2["router_restarted"] is False  # Engine promo never restarts llama-swap!

        # 3. 1-command rollback reverts cleanly to b5000
        rb = await mgr.rollback(
            component="llama.cpp:baseline",
            hw=hw,
            config_validator=validate_llama_swap_yaml,
        )
        assert rb["active_version"] == "b5000"
        assert rb["rolled_back_from"] == "b5100"
        assert store.load_upstream_lock().components["llama.cpp:baseline"].active_version == "b5000"

        # 4. Breaking removed CLI flag causes verdict="fail"
        rep_break = await mgr.assess(
            component="llama.cpp:baseline",
            candidate_version="b5200-broken",
            source=engine_v2_tar,
            binary_relpath="bin/llama-server",
            hw=hw,
            required_flags={"--nonexistent-removed-flag"},
        )
        assert rep_break.verdict == "fail"
        assert rep_break.flag_diff is not None
        assert "--nonexistent-removed-flag" in rep_break.flag_diff["breaking_removed_flags"]


@pytest.mark.asyncio
async def test_promote_llama_swap_restarts_detached_sibling_router(tmp_path: Path) -> None:
    """Promoting llama-swap with restart_router_if_needed=True must restart the detached sibling process."""
    import asyncio
    import socket

    import httpx

    from chassis.core.models import RolesConfig
    from chassis.router.compiler import compile_llama_swap_config, stage_and_promote_router_config
    from chassis.router.lifecycle import RouterLifecycleManager

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    store.save_hardware(hw)
    settings = store.load_settings()
    settings.router_port = port
    store.save_settings(settings)

    compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=[], roles=RolesConfig())
    stage_and_promote_router_config(workspace=ws, compiled=compiled, validator=validate_llama_swap_yaml)

    swap_v1_tar = _package_tarball(tmp_path, "swap_v285", FAKE_SWAP_SCRIPT, "llama-swap")
    swap_v2_tar = _package_tarball(tmp_path, "swap_v286", FAKE_SWAP_SCRIPT, "llama-swap")

    lifecycle = RouterLifecycleManager(ws, settings)
    try:
        async with Database(ws.db_path) as db:
            await db.migrate()
            mgr = UpdateManager(
                workspace=ws,
                config_store=store,
                db=db,
                recovery=RecoveryJournalManager(ws),
                registry=build_default_registry(),
                router_lifecycle=lifecycle,
                nvml_backend=nvml,
            )

            await mgr.assess(
                component="llama-swap",
                candidate_version="v285",
                source=swap_v1_tar,
                binary_relpath="llama-swap",
                hw=hw,
            )
            promo1 = await mgr.promote(
                component="llama-swap",
                version="v285",
                hw=hw,
                config_validator=validate_llama_swap_yaml,
                restart_router_if_needed=True,
            )
            assert promo1["router_restarted"] is False  # Not yet running

            # Start detached sibling llama-swap v285
            v1_bin = ws.resolve_component_binary(store.load_upstream_lock(), "llama-swap")
            lifecycle.ensure_running(v1_bin, ws.llama_swap_yaml)
            pid_v1 = lifecycle.status().pid
            assert pid_v1 is not None

            # Wait briefly for v285 to answer /v1/models
            async with httpx.AsyncClient(timeout=2.0) as client:
                for _ in range(30):
                    try:
                        r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                        if r.status_code == 200:
                            break
                    except Exception:
                        await asyncio.sleep(0.1)
                else:
                    raise AssertionError("v285 FakeLlamaSwap did not become ready")

            # Promote v286 and verify sibling router restarts with a fresh PID
            await mgr.assess(
                component="llama-swap",
                candidate_version="v286",
                source=swap_v2_tar,
                binary_relpath="llama-swap",
                hw=hw,
            )
            promo2 = await mgr.promote(
                component="llama-swap",
                version="v286",
                hw=hw,
                config_validator=validate_llama_swap_yaml,
                restart_router_if_needed=True,
            )
            assert promo2["router_restarted"] is True
            assert promo2["active_version"] == "v286"
            pid_v2 = lifecycle.status().pid
            assert pid_v2 is not None and pid_v2 != pid_v1

            async with httpx.AsyncClient(timeout=2.0) as client:
                for _ in range(30):
                    try:
                        r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                        if r.status_code == 200:
                            break
                    except Exception:
                        await asyncio.sleep(0.1)
                else:
                    raise AssertionError("v286 FakeLlamaSwap did not become ready after restart")
    finally:
        lifecycle.stop()
