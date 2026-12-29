"""Phase 2.4 & Real-Binary Contract Verification tests."""

from __future__ import annotations

import os
import stat
import tarfile
from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    ApiRole,
    RolesConfig,
    SettingsConfig,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
)
from chassis.core.recovery import AUTH_NOT_EXISTED_SENTINEL, RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.ecosystem.leases import LeaseConflictError, LeaseManager
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.router.client import RouterClient
from chassis.router.compiler import (
    RouterValidationError,
    compile_llama_swap_config,
    stage_and_promote_router_config,
)
from chassis.updates.canary import run_router_canary
from chassis.updates.manager import UpdateManager
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 3090",
                gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


def _make_engine_tar(tmp_path: Path, name: str, script_body: str) -> Path:
    src_dir = tmp_path / f"src_{name}"
    (src_dir / "bin").mkdir(parents=True, exist_ok=True)
    bin_path = src_dir / "bin" / "llama-server"
    bin_path.write_text(script_body, encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR)
    tar_path = tmp_path / f"{name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bin_path, arcname="bin/llama-server")
    return tar_path


@pytest.mark.asyncio
async def test_cross_process_assess_promote_verdict_fail_and_validate_rollback(tmp_path: Path) -> None:
    """Assess -> fresh UpdateManager -> promote works across processes; fail verdict blocked without force; failed validate leaves lock untouched & deletes pending.yaml."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    hw = _hw()
    registry = build_registry(ws)
    recovery = RecoveryJournalManager(ws)

    good_tar = _make_engine_tar(
        tmp_path,
        "good",
        "#!/bin/sh\necho '--port --ctx-size --host --parallel --jinja'\n",
    )
    bad_tar = _make_engine_tar(
        tmp_path,
        "bad",
        "#!/bin/sh\necho '--only-unrelated-flag'\n",
    )

    async with Database(ws.db_path) as db:
        await db.migrate()
        mgr1 = UpdateManager(
            workspace=ws,
            config_store=store,
            db=db,
            recovery=recovery,
            registry=registry,
        )
        # 1. Assess a passing candidate
        rep_ok = await mgr1.assess(
            component="llama.cpp:baseline",
            candidate_version="b6000",
            source=good_tar,
            binary_relpath="bin/llama-server",
            hw=hw,
            required_flags={"--port", "--jinja"},
        )
        assert rep_ok.verdict == "pass"

        # 2. Fresh UpdateManager instance (simulating separate CLI process / daemon restart) promotes without in-memory cache
        mgr2 = UpdateManager(
            workspace=ws,
            config_store=store,
            db=db,
            recovery=recovery,
            registry=registry,
        )
        promo = await mgr2.promote(
            component="llama.cpp:baseline",
            version="b6000",
            hw=hw,
            config_validator=validate_llama_swap_yaml,
            restart_router_if_needed=False,
        )
        assert promo["active_version"] == "b6000"

        # 3. Assess a FAILING candidate (missing required flags) -> promote without force MUST raise ValueError
        rep_bad = await mgr2.assess(
            component="llama.cpp:baseline",
            candidate_version="b6001",
            source=bad_tar,
            binary_relpath="bin/llama-server",
            hw=hw,
            required_flags={"--port", "--jinja"},
        )
        assert rep_bad.verdict == "fail"
        with pytest.raises(ValueError, match="verdict is 'fail'"):
            await mgr2.promote(
                component="llama.cpp:baseline",
                version="b6001",
                hw=hw,
                config_validator=validate_llama_swap_yaml,
                restart_router_if_needed=False,
            )

        # 4. Failed -validate MUST leave upstream.lock.json untouched and delete llama-swap.pending.yaml
        config = RunConfig(
            config_id="s1",
            status="ready",
            artifact_id="sha256:abc",
            engine_component="llama.cpp:baseline",
            placement=ConfigPlacement(
                gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)],
                calibrated_capacities_mib={"gpu0": 8000},
            ),
            runtime=ConfigRuntime(n_ctx=4096, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
        )
        store.save_config(config)
        with pytest.raises(RouterValidationError):
            await mgr2.promote(
                component="llama.cpp:baseline",
                version="b6001",
                hw=hw,
                config_validator=lambda _p: (False, "synthetic validation error"),
                restart_router_if_needed=False,
                force=True,
            )
        assert not ws.llama_swap_pending_yaml.exists()
        assert store.load_upstream_lock().components["llama.cpp:baseline"].active_version == "b6000"


@pytest.mark.asyncio
async def test_restrictive_lease_preserves_daemon_key_and_boot_replay_deletes_temp_auth(tmp_path: Path) -> None:
    """Restrictive lease keeps daemon's CHASSIS_ROUTER_API_KEY, blocks second restrictive lease (409), and replays deletion when no prior auth.yaml existed."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)
    secrets.set_secret("CHASSIS_ROUTER_API_KEY", "chs_daemon_admin_key")
    recovery = RecoveryJournalManager(ws)
    hw = _hw()

    config = RunConfig(
        config_id="lease-config",
        status="ready",
        artifact_id="sha256:abc",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)],
            calibrated_capacities_mib={"gpu0": 8000},
        ),
    )
    slot2 = RunConfig(
        config_id="other-config",
        status="ready",
        artifact_id="sha256:def",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[]),
    )
    store.save_config(config)
    store.save_config(slot2)

    async with Database(ws.db_path) as db:
        await db.migrate()
        mgr = LeaseManager(
            workspace=ws,
            config_store=store,
            secrets=secrets,
            recovery=recovery,
            audit_repo=AuditRepository(db),
            router_client=RouterClient(base_url="http://127.0.0.1:8080"),
            registry=build_registry(ws),
            artifact_registry=ArtifactRegistry(ws, store),
            hw_provider=lambda: hw,
        )
        assert not ws.auth_yaml.exists()
        acquired = await mgr.acquire(
            mode="router_exclusive",
            owner="plugin:chariot",
            target_config_id="lease-config",
            restrict_router_auth=True,
        )
        # Both leased key AND daemon admin key are accepted by auth.yaml!
        assert secrets.verify_router_api_key(acquired["scoped_router_api_key"]) is True
        assert secrets.verify_router_api_key("chs_daemon_admin_key") is True
        # Recovery journal recorded AUTH_NOT_EXISTED_SENTINEL since no prior auth.yaml existed
        assert recovery.load().auth_yaml_backup_path == AUTH_NOT_EXISTED_SENTINEL

        # Concurrent second restrictive lease on disjoint pool MUST raise LeaseConflictError
        with pytest.raises(LeaseConflictError, match="already restricted"):
            await mgr.acquire(
                mode="router_exclusive",
                owner="plugin:canary",
                target_config_id="other-config",
                restrict_router_auth=True,
            )

        # Simulate crash replay: auth_restorer deletes temporary auth.yaml when sentinel is recorded
        async def _restore_auth(p: Path) -> None:
            if str(p) == AUTH_NOT_EXISTED_SENTINEL:
                ws.auth_yaml.unlink(missing_ok=True)
            else:
                secrets.restore_auth_yaml(p)

        report = await recovery.replay(auth_restorer=_restore_auth)
        assert report.auth_restored is True
        assert not ws.auth_yaml.exists()
        await mgr.stop()


def test_router_compiler_skips_unknown_engine_before_role_validation_and_cleans_pending(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    hw = _hw()
    good_slot = RunConfig(
        config_id="good-config",
        status="ready",
        artifact_id="sha256:1",
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)],
            calibrated_capacities_mib={"gpu0": 8000},
        ),
    )
    bad_engine_slot = RunConfig(
        config_id="mystery-config",
        status="ready",
        artifact_id="sha256:2",
        engine_component="nonexistent:engine",
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:09:00.0", gpu_uuid=hw.gpus[0].gpu_uuid)],
        ),
    )
    roles = RolesConfig(roles=[ApiRole(id="chat", label="Chat", config_id="good-config")])
    compiled = compile_llama_swap_config(
        workspace=ws,
        hw=hw,
        configs=[good_slot, bad_engine_slot],
        roles=roles,
        settings=SettingsConfig(),
    )
    assert "good-config" in compiled.config["models"]
    assert "mystery-config" not in compiled.config["models"]
    assert any("nonexistent:engine" in w for w in compiled.warnings)

    with pytest.raises(RouterValidationError):
        stage_and_promote_router_config(
            workspace=ws,
            compiled=compiled,
            validator=lambda _p: (False, "invalid"),
        )
    assert not ws.llama_swap_pending_yaml.exists()


@pytest.mark.real_binaries
@pytest.mark.asyncio
async def test_real_llama_swap_router_canary(tmp_path: Path) -> None:
    """Real-binary contract lane: runs run_router_canary against an actual installed llama-swap binary."""
    if os.environ.get("CHASSIS_REAL_BINARIES") != "1":
        pytest.skip("Set CHASSIS_REAL_BINARIES=1 to run real-binary contract tests")
    chassis_home = Path(os.environ.get("CHASSIS_HOME", str(Path.home() / ".chassis")))
    pkg_dir = chassis_home / "data" / "bin" / "pkg" / "llama-swap"
    candidates = sorted(pkg_dir.rglob("llama-swap")) if pkg_dir.is_dir() else []
    real_bin = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if real_bin is None:
        pytest.skip(f"No executable llama-swap binary found under {pkg_dir}")

    ws = Workspace(tmp_path / "real_ws")
    ws.ensure_layout()
    report = await run_router_canary(
        workspace=ws,
        candidate_router_bin=real_bin,
        hw=_hw(),
    )
    failed = [c for c in report.checks if not c.passed]
    assert report.passed, f"Real llama-swap canary failed checks: {failed}"
