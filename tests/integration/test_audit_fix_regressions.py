"""Targeted regression tests covering every issue fixed in the Chassis audit plan."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from chassis.bench.runner import (
    _expand_tuning_knob_kv_quants,
    _expand_tuning_knob_variants,
    _snapshot_gpu_metrics,
)
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    PluginManifest,
    PowerProfile,
    RigMode,
    RolesConfig,
    SettingsConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotScheduling,
    VirtualAlias,
    utc_now_iso,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.db.repos.telemetry_repo import GpuTelemetrySample
from chassis.ecosystem.leases import LeaseConflictError, LeaseManager
from chassis.engines.registry import build_registry
from chassis.hardware.power import bundled_priv_helper_sha256
from chassis.hardware.probe import probe_hardware
from chassis.hardware.telemetry import detect_vram_drift
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.hf_downloader import _is_hf_xet_active
from chassis.router.client import RouterClient
from chassis.router.compiler import compile_llama_swap_config
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.router.service import RouterService
from chassis.updates.canary import run_engine_canary
from chassis.updates.manager import UpdateManager
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml, make_single_3090_nvml


def test_snapshot_gpu_metrics_uses_real_nvml_session_when_backend_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When nvml=None (production daemon), _snapshot_gpu_metrics must open NvmlSession(None)."""
    fake_nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=fake_nvml)
    target_uuid = hw.gpus[0].gpu_uuid

    opened: list[Any] = []

    class _FakeSession:
        def __init__(self, backend: Any = None) -> None:
            opened.append(backend)

        def __enter__(self) -> Any:
            return fake_nvml

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("chassis.bench.runner.NvmlSession", _FakeSession)
    snap = _snapshot_gpu_metrics(None, hw, {target_uuid})
    assert opened == [None]
    assert target_uuid in snap
    assert snap[target_uuid]["vram_total_mib"] == hw.gpus[0].vram_total_mib
    assert snap[target_uuid]["power_limit_w"] == 300.0


def test_tuning_knob_rendering_dedup_kv_quant_and_min_sm() -> None:
    """Tuning knobs must render {{value}}, never duplicate flags, and respect min_sm."""
    reg = build_registry()

    # 1. llama.cpp:baseline: no duplicate -ub flags and no raw {{value}} templates
    llama_adapter = reg.get("llama.cpp:baseline")
    llama_variants = _expand_tuning_knob_variants(llama_adapter, "exhaustive")
    assert len(llama_variants) >= 3
    for var in llama_variants:
        args = var.get("extra_args", [])
        assert "{{value}}" not in " ".join(args)
        assert args.count("-ub") <= 1
        assert args.count("--flash-attn") <= 1

    # 2. vllm:baseline: runtime.kv_quant knob respects min_sm (fp8 allowed on sm_120, filtered on sm_86)
    vllm_adapter = reg.get("vllm:baseline")
    hw_ampere = probe_hardware(nvml_backend=make_single_3090_nvml())
    hw_mixed = probe_hardware(nvml_backend=make_heterogeneous_dual_nvml())
    gpu_5090 = next(g for g in hw_mixed.gpus if g.sm_major >= 12)
    hw_blackwell = HardwareProfile(
        os_name="Linux",
        os_release="6.8",
        gpus=[gpu_5090],
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=57344, ram_available_mib=57344),
    )

    kv_ampere = _expand_tuning_knob_kv_quants(vllm_adapter, "reasonable", hw=hw_ampere)
    kv_blackwell = _expand_tuning_knob_kv_quants(vllm_adapter, "reasonable", hw=hw_blackwell)
    assert kv_ampere is not None
    assert [q.k for q in kv_ampere] == ["auto"]
    assert kv_blackwell is not None
    assert "fp8" in [q.k for q in kv_blackwell]

    vllm_variants = _expand_tuning_knob_variants(vllm_adapter, "exhaustive", hw=hw_blackwell)
    for var in vllm_variants:
        args = var.get("extra_args", [])
        assert "{{value}}" not in " ".join(args)
        assert args.count("--gpu-memory-utilization") <= 1


@pytest.mark.asyncio
async def test_update_manager_baseline_passed_query_and_staged_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UpdateManager must query status='passed' trials for canary baseline and list staged candidates."""
    from chassis.updates.canary import CanaryReport

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    reg = build_registry(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    gpu0 = hw.gpus[0]

    slot = SlotConfig(
        slot_id="slot-a",
        artifact_id="art-a",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool=gpu0.pool, pci_bus_id=gpu0.pci_bus_id, gpu_uuid=gpu0.gpu_uuid)]
        ),
    )
    art = ModelArtifact(
        artifact_id="art-a",
        name="demo.gguf",
        path=str(tmp_path / "demo.gguf"),
        format="gguf",
        size_bytes=1024,
        sha256="abc123",
    )
    cand_bin = tmp_path / "llama-server"
    cand_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cand_bin.chmod(0o755)

    seen_baseline: list[float | None] = []

    async def _fake_canary(**kwargs: Any) -> CanaryReport:
        seen_baseline.append(kwargs.get("baseline_decode_tps"))
        return CanaryReport(target="llama.cpp:baseline", passed=True, metrics={"decode_tps": 90.0})

    monkeypatch.setattr("chassis.updates.manager.run_engine_canary", _fake_canary)

    async with Database(ws.db_path) as db:
        await db.migrate()
        bench_repo = BenchmarkRepository(db)
        await bench_repo.create_run(
            run_id="run-1",
            mode="target_ctx",
            profile_name="quick",
            artifact_sha256="abc123",
            config={"trials": []},
            slot_id="slot-a",
        )
        await bench_repo.create_trial(
            trial_id="t-1",
            run_id="run-1",
            seq=0,
            engine_component="llama.cpp:baseline",
            engine_version="b5000",
            offload_strategy="vram_only",
            quality_shortcuts=[],
            n_ctx=8192,
            parallel=1,
            prompt_fill_tokens=4096,
            kv_quant_k="q8_0",
            kv_quant_v="q8_0",
            power_cap_w=300,
        )
        await bench_repo.update_trial(
            "t-1",
            status="passed",
            client_decode_tps=88.5,
            sanity_passed=1,
        )

        mgr = UpdateManager(
            workspace=ws,
            config_store=store,
            db=db,
            recovery=RecoveryJournalManager(ws),
            registry=reg,
            router_lifecycle=RouterLifecycleManager(ws),
        )
        await mgr.assess(
            component="llama.cpp:baseline",
            candidate_version="b5100",
            source=str(cand_bin),
            binary_relpath="llama-server",
            hw=hw,
            canary_slot=slot,
            canary_artifact=art,
        )
        assert seen_baseline == [pytest.approx(88.5)]

        candidates = mgr.list_staged_candidates()
        assert "llama.cpp:baseline" in candidates
        assert candidates["llama.cpp:baseline"][0]["version"] == "b5100"


@pytest.mark.asyncio
async def test_canary_respects_active_lease_conflict(tmp_path: Path) -> None:
    """run_engine_canary must fail cleanly if another lease holds the target GPU."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    reg = build_registry(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    gpu0 = hw.gpus[0]

    slot = SlotConfig(
        slot_id="slot-canary",
        artifact_id="art-1",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool=gpu0.pool, pci_bus_id=gpu0.pci_bus_id, gpu_uuid=gpu0.gpu_uuid)]
        ),
    )
    store.save_slot(slot)
    art = ModelArtifact(
        artifact_id="art-1",
        name="demo.gguf",
        path=str(tmp_path / "demo.gguf"),
        format="gguf",
        size_bytes=1024,
        sha256="a" * 64,
    )
    stub_bin = tmp_path / "llama-server"
    stub_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub_bin.chmod(0o755)

    class _FakeRouter:
        base_url = "http://127.0.0.1:8080"

        async def pause_slot(self, sid: str) -> None:
            return None

        async def unload_slot(self, sid: str) -> None:
            return None

        async def resume_slot(self, sid: str) -> None:
            return None

    async with Database(ws.db_path) as db:
        await db.migrate()
        lm = LeaseManager(
            workspace=ws,
            config_store=store,
            secrets=SecretsStore(ws),
            recovery=RecoveryJournalManager(ws),
            audit_repo=AuditRepository(db),
            router_client=_FakeRouter(),  # type: ignore[arg-type]
            registry=reg,
            artifact_registry=ArtifactRegistry(ws, store, engine_registry=reg),
            hw_provider=lambda: hw,
            nvml_backend=nvml,
        )
        # Pre-acquire a lease on the same GPU
        await lm.acquire(
            owner="plugin:chariot",
            mode="router_exclusive",
            target_slot_id="slot-canary",
            ttl_seconds=120,
        )

        with pytest.raises(LeaseConflictError):
            await run_engine_canary(
                workspace=ws,
                slot=slot,
                artifact=art,
                adapter=reg.get("llama.cpp:baseline"),
                candidate_binary=stub_bin,
                hw=hw,
                recovery=RecoveryJournalManager(ws),
                lease_manager=lm,
            )


def test_vllm_use_model_name_and_fallback_pool_key(tmp_path: Path) -> None:
    """vLLM without LoRA emits useModelName; RouterService fallback uses g.pool & vram_usable_mib."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    gpu0 = hw.gpus[0]

    art_dir = tmp_path / "qwen3-sf"
    art_dir.mkdir()
    (art_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    art = ModelArtifact(
        artifact_id="art-vllm",
        name="Qwen3-8B",
        path=str(art_dir),
        format="safetensors",
        size_bytes=4 * 1024**3,
        sha256="b" * 64,
    )
    slot = SlotConfig(
        slot_id="qwen3-vllm-plain",
        status="uncalibrated",
        artifact_id=art.artifact_id,
        engine_component="vllm:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool=gpu0.pool, pci_bus_id=gpu0.pci_bus_id, gpu_uuid=gpu0.gpu_uuid)]
        ),
        virtual_aliases=[
            VirtualAlias(alias_id="qwen3-vllm-think", set_params={"temperature": 0.7})
        ],
    )
    reg = build_registry(ws)
    compiled = compile_llama_swap_config(
        workspace=ws,
        hw=hw,
        slots=[slot],
        roles=RolesConfig(),
        settings=SettingsConfig(),
        registry=reg,
    )
    model_cfg = compiled.config["models"]["qwen3-vllm-plain"]
    # Without LoRA model override, useModelName pins upstream model name for RoleAliases
    assert model_cfg["useModelName"] == "qwen3-vllm-plain"
    # Exclusive GPU pool claims full usable pool ceiling
    assert model_cfg["capacities"][gpu0.pool] == gpu0.vram_usable_mib

    # RouterService._compute_fallback_estimates must key by g.pool (gpu0, not gpu:0)
    svc = RouterService(
        workspace=ws,
        config_store=store,
        registry=reg,
        router_client=RouterClient("http://127.0.0.1:1"),
        router_lifecycle=RouterLifecycleManager(ws),
        hw_provider=lambda: hw,
        artifacts_provider=lambda: [art],
    )
    fallback = svc._compute_fallback_estimates([slot], hw, {art.artifact_id: art})
    assert gpu0.pool in fallback[slot.slot_id]
    assert fallback[slot.slot_id][gpu0.pool] == gpu0.vram_usable_mib


def test_plugin_scope_enforcement_lease_ownership_and_icon_allowlist(tmp_path: Path) -> None:
    """Enforce power:write on mode switch, cross-plugin lease isolation, and /chassis-icon.svg LAN access."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = SettingsConfig(
        lan_enabled=True,
        power_enabled=True,
        power_profiles=[PowerProfile(id="eco", label="Eco", limits_w={"0000:01:00.0": 220})],
    )
    store.save_settings(settings)

    roles = RolesConfig(
        active_mode="daily_driver",
        modes={
            "daily_driver": RigMode(label="Daily", power_profile=None, roles={}),
            "eco_mode": RigMode(label="Eco Mode", power_profile="eco", roles={}),
        },
    )
    store.save_roles(roles)

    secrets = SecretsStore(ws)
    secrets.set_secret("CHASSIS_ADMIN_TOKEN", "admin-secret-token")

    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    gpu0 = hw.gpus[0]
    store.save_slot(
        SlotConfig(
            slot_id="slot-1",
            artifact_id="art-1",
            engine_component="llama.cpp:baseline",
            placement=SlotPlacement(
                gpus=[SlotGpuBinding(pool=gpu0.pool, pci_bus_id=gpu0.pci_bus_id, gpu_uuid=gpu0.gpu_uuid)]
            ),
            scheduling=SlotScheduling(ttl_seconds=60),
        )
    )

    class _EnabledPower:
        enabled = True

        async def apply_power_limits(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {}

    app = create_app(
        workspace=ws,
        nvml_backend=nvml,
        router_base_url="http://127.0.0.1:1",
        config_validator=lambda _p: (True, ""),
        start_telemetry=False,
        start_router_sse=False,
    )
    app.state.chassis.power_controller = _EnabledPower()

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        admin_hdr = {"Authorization": "Bearer admin-secret-token"}

        # 1. /chassis-icon.svg is allowed without auth on LAN (returns 404 or 200, never 401)
        icon_resp = client.get("/chassis-icon.svg")
        assert icon_resp.status_code != 401

        # 2. Register plugin A (roles:write + leases:write, NO power:write) and plugin B (leases:write)
        p_a = PluginManifest(
            id="plug-a",
            name="Plugin A",
            version="1.0.0",
            ui={
                "tab_label": "Plug A",
                "icon": "box",
                "route": "/plugins/plug-a/",
                "mount_mode": "proxy_first_party",
            },
            runtime={"upstream_url": "http://127.0.0.1:8491"},
            permissions=["roles:write", "leases:write"],
        )
        p_b = PluginManifest(
            id="plug-b",
            name="Plugin B",
            version="1.0.0",
            ui={
                "tab_label": "Plug B",
                "icon": "box",
                "route": "/plugins/plug-b/",
                "mount_mode": "proxy_first_party",
            },
            runtime={"upstream_url": "http://127.0.0.1:8492"},
            permissions=["leases:write"],
        )
        r_a = client.post("/api/v1/plugins", json=p_a.model_dump(mode="json"), headers=admin_hdr)
        assert r_a.status_code == 201, r_a.text
        tok_a = r_a.json()["token"]
        r_b = client.post("/api/v1/plugins", json=p_b.model_dump(mode="json"), headers=admin_hdr)
        assert r_b.status_code == 201, r_b.text
        tok_b = r_b.json()["token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # 3. Plugin A without power:write MUST get 403 activating eco_mode and NOT mutate roles.yaml
        mode_resp = client.post("/api/v1/modes/eco_mode/activate", headers=hdr_a)
        assert mode_resp.status_code == 403
        assert store.load_roles().active_mode == "daily_driver"

        # 4. Plugin A acquires lease; Plugin B gets 403 renewing or releasing it
        acq = client.post(
            "/api/v1/leases",
            json={"mode": "router_exclusive", "target_slot_id": "slot-1", "ttl_seconds": 300},
            headers=hdr_a,
        )
        assert acq.status_code == 201
        acq_data = acq.json()
        lease_id = acq_data["lease_id"]
        # Warning surfaced because slot ttl_seconds=60 < lease ttl_seconds=300
        assert acq_data.get("warnings")

        assert client.post(f"/api/v1/leases/{lease_id}/renew", json={"extend_seconds": 60}, headers=hdr_b).status_code == 403
        assert client.delete(f"/api/v1/leases/{lease_id}", headers=hdr_b).status_code == 403

        # Plugin A can renew and release its own lease
        assert client.post(f"/api/v1/leases/{lease_id}/renew", json={"extend_seconds": 60}, headers=hdr_a).status_code == 200
        assert client.delete(f"/api/v1/leases/{lease_id}", headers=hdr_a).status_code == 200

        # 5. GET /api/v1/updates includes staged_candidates key
        upd = client.get("/api/v1/updates", headers=admin_hdr)
        assert upd.status_code == 200
        assert "staged_candidates" in upd.json()


@pytest.mark.asyncio
async def test_lease_restrict_router_auth_requires_auth_file(tmp_path: Path) -> None:
    """restrict_router_auth=True must fail fast if llama-swap.yaml lacks authFile."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    ws.llama_swap_yaml.write_text("models: {}\n", encoding="utf-8")
    store = ConfigStore(ws)
    reg = build_registry(ws)
    nvml = make_single_3090_nvml()
    hw = probe_hardware(nvml_backend=nvml)
    gpu0 = hw.gpus[0]
    store.save_slot(
        SlotConfig(
            slot_id="slot-auth",
            artifact_id="art-1",
            engine_component="llama.cpp:baseline",
            placement=SlotPlacement(
                gpus=[SlotGpuBinding(pool=gpu0.pool, pci_bus_id=gpu0.pci_bus_id, gpu_uuid=gpu0.gpu_uuid)]
            ),
        )
    )
    async with Database(ws.db_path) as db:
        await db.migrate()
        lm = LeaseManager(
            workspace=ws,
            config_store=store,
            secrets=SecretsStore(ws),
            recovery=RecoveryJournalManager(ws),
            audit_repo=AuditRepository(db),
            router_client=RouterClient("http://127.0.0.1:1"),
            registry=reg,
            artifact_registry=ArtifactRegistry(ws, store, engine_registry=reg),
            hw_provider=lambda: hw,
            nvml_backend=nvml,
        )
        with pytest.raises(ValueError, match="authFile"):
            await lm.acquire(
                owner="plugin:chariot",
                mode="router_exclusive",
                target_slot_id="slot-auth",
                restrict_router_auth=True,
            )


def test_multislot_vram_drift_sums_baselines_with_process_vram() -> None:
    """Co-loaded multi-slot GPUs must sum baselines even when process_vram_by_uuid is present."""
    gpu_uuid = "GPU-aaaa-bbbb"
    slot_a = SlotConfig(
        slot_id="slot-a",
        status="ready",
        artifact_id="a",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid=gpu_uuid)],
            observed_peak_mib={"gpu0": 8000},
        ),
    )
    slot_b = SlotConfig(
        slot_id="slot-b",
        status="ready",
        artifact_id="b",
        engine_component="llama.cpp:baseline",
        placement=SlotPlacement(
            gpus=[SlotGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid=gpu_uuid)],
            observed_peak_mib={"gpu0": 8000},
        ),
    )
    sample = GpuTelemetrySample(
        ts=utc_now_iso(),
        gpu_uuid=gpu_uuid,
        pci_bus_id="0000:01:00.0",
        vram_used_mib=16200,
        vram_total_mib=24576,
    )
    # Combined observed VRAM = 15800 MiB across both co-loaded slots (vs combined baseline 16000 MiB)
    alerts = detect_vram_drift(
        slot_a,
        [sample],
        threshold_pct=15.0,
        process_vram_by_uuid={gpu_uuid: 15800},
        active_slots_on_gpu=[slot_a, slot_b],
    )
    assert alerts == []


@pytest.mark.asyncio
async def test_recovery_replay_preserves_entries_without_restorer(tmp_path: Path) -> None:
    """RecoveryJournalManager.replay() must NOT drop dirty entries whose restorer is None or fails."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    rec = RecoveryJournalManager(ws)
    rec.record_power_baseline("0000:01:00.0", 300)
    rec.record_paused_slots(["slot-1"])

    resumed: list[str] = []

    async def _resume(slots: list[str]) -> None:
        resumed.extend(slots)

    report = await rec.replay(power_restorer=None, router_resumer=_resume)
    assert resumed == ["slot-1"]
    assert report.resumed_slots == ["slot-1"]
    assert report.restored_power_limits == {}
    # Power baseline MUST remain dirty in journal!
    remaining = rec.load()
    assert remaining.baseline_power_limits_w == {"0000:01:00.0": 300}
    assert remaining.paused_slots == []


def test_caching_log_rotation_systemd_quoting_xet_and_packaged_helper(tmp_path: Path) -> None:
    """Verify ConfigStore/SecretsStore caches, log rotation, systemd quoting, honest Xet, and helper."""
    ws = Workspace(tmp_path / "dir with space" / "ws")
    ws.ensure_layout()

    # 1. ConfigStore & SecretsStore cache invalidation + defensive copies
    store = ConfigStore(ws)
    store.save_settings(SettingsConfig(daemon_port=9001))
    s1 = store.load_settings()
    s1.daemon_port = 1111  # mutate returned copy
    assert store.load_settings().daemon_port == 9001
    store.save_settings(SettingsConfig(daemon_port=9002))
    assert store.load_settings().daemon_port == 9002

    secrets = SecretsStore(ws)
    secrets.set_secret("ADMIN_TOKEN", "tok1")
    e1 = secrets.load_env()
    e1["ADMIN_TOKEN"] = "mutated"
    assert secrets.load_env()["ADMIN_TOKEN"] == "tok1"
    secrets.set_secret("ADMIN_TOKEN", "tok2")
    assert secrets.load_env()["ADMIN_TOKEN"] == "tok2"

    # 2. RouterLifecycleManager log rotation & systemd quoting
    rlm = RouterLifecycleManager(ws)
    rlm.log_file.write_bytes(b"x" * 2048)
    rlm._rotate_log_if_needed(max_bytes=1024)
    assert not rlm.log_file.exists()
    backup = rlm.log_file.with_name("llama-swap.log.1")
    assert backup.is_file() and backup.stat().st_size == 2048

    unit = rlm.render_systemd_user_unit(tmp_path / "dir with space" / "llama-swap")
    assert f'"{(tmp_path / "dir with space" / "llama-swap").resolve()}"' in unit
    assert f'"{ws.llama_swap_yaml.resolve()}"' in unit

    # 3. Honest Xet reporting & packaged priv-helper
    assert _is_hf_xet_active() is False
    helper_pkg = Path(__file__).resolve().parents[2] / "src" / "chassis" / "hardware" / "scripts" / "chassis-priv-helper"
    assert helper_pkg.is_file()
    assert os.access(helper_pkg, os.X_OK)
    assert bundled_priv_helper_sha256() is not None
