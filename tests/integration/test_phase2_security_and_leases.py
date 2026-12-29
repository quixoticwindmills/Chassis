"""Phase 2 integration: lease admin-token preservation, Option B daemon auth, crash replay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    RolesConfig,
    SettingsConfig,
    RunConfig,
    ConfigGpuBinding,
    ConfigPlacement,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore, hash_api_key
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.ecosystem.leases import LeaseManager
from chassis.hardware.probe import probe_hardware
from chassis.router.client import RouterClient
from chassis.router.compiler import compile_llama_swap_config
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml


class _StubRouter:
    base_url = "http://127.0.0.1:8080"
    admin_token_provider = None

    def __init__(self) -> None:
        self.paused: list[str] = []
        self.resumed: list[str] = []

    async def pause_config(self, sid: str) -> None:
        self.paused.append(sid)

    async def resume_config(self, sid: str) -> None:
        self.resumed.append(sid)

    async def unload_config(self, sid: str) -> None:
        pass

    async def running_models(self) -> dict:
        return {}


class _StubAudit:
    async def record(self, **kwargs) -> None:
        pass


def _make_lease_manager(ws: Workspace, store: ConfigStore, secrets: SecretsStore, hw, router: _StubRouter):
    return LeaseManager(
        workspace=ws, config_store=store, secrets=secrets,
        recovery=RecoveryJournalManager(ws), audit_repo=_StubAudit(),
        router_client=router, registry=SimpleNamespace(), artifact_registry=SimpleNamespace(),
        hw_provider=lambda: hw,
    )


def _setup(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)
    orig, _ = secrets.add_router_api_key("chs_original_key")
    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    configs = []
    for sid in ("config-a", "config-b"):
        config = RunConfig(config_id=sid, status="ready", artifact_id="sha256:abc",
                          engine_component="llama.cpp:baseline",
                          placement=ConfigPlacement(
                              gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id=hw.gpus[0].pci_bus_id,
                                                   gpu_uuid=hw.gpus[0].gpu_uuid)],
                              calibrated_capacities_mib={"gpu0": 10000}))
        store.save_config(config)
        configs.append(config)
    compiled = compile_llama_swap_config(workspace=ws, hw=hw, configs=configs, roles=RolesConfig(), auth_enabled=True)
    ws.llama_swap_yaml.write_text(compiled.yaml_text, encoding="utf-8")
    return ws, store, secrets, hw, orig


@pytest.mark.asyncio
async def test_router_exclusive_preserves_admin_and_restores_on_release(tmp_path: Path) -> None:
    ws, store, secrets, hw, orig = _setup(tmp_path)
    router = _StubRouter()
    mgr = _make_lease_manager(ws, store, secrets, hw, router)
    recovery = RecoveryJournalManager(ws)

    lease = await mgr.acquire(mode="router_exclusive", owner="plugin:x", target_config_id="config-a",
                              ttl_seconds=60, restrict_router_auth=True)
    admin = secrets.get_router_admin_token()
    assert admin
    keys = secrets.load_auth_keys()
    assert hash_api_key(admin) in keys and hash_api_key(lease["scoped_router_api_key"]) in keys
    assert hash_api_key(orig) not in keys
    assert lease["paused_configs"] == ["config-b"]
    # RouterClient bound to the manager's admin provider sends the admin Bearer.
    assert RouterClient(base_url=router.base_url, admin_token_provider=router.admin_token_provider)._headers() == {
        "Authorization": f"Bearer {admin}"}

    assert await mgr.release(lease["lease_id"]) is True
    assert secrets.verify_router_api_key(orig) is True
    assert hash_api_key(admin) in secrets.load_auth_keys()  # admin survives restore
    assert router.resumed == ["config-b"]
    assert recovery.load().paused_configs == [] and recovery.load().is_dirty() is False


@pytest.mark.asyncio
async def test_router_exclusive_crash_replay_restores_auth_and_paused(tmp_path: Path) -> None:
    ws, store, secrets, hw, orig = _setup(tmp_path)
    router = _StubRouter()
    mgr = _make_lease_manager(ws, store, secrets, hw, router)
    await mgr.acquire(mode="router_exclusive", owner="plugin:x", target_config_id="config-a",
                      ttl_seconds=60, restrict_router_auth=True)
    recovery = RecoveryJournalManager(ws)
    journal = recovery.load()
    assert journal.paused_configs == ["config-b"] and journal.auth_yaml_backup_path

    resumed: list[str] = []
    async def _resume(configs: list[str]) -> None:
        resumed.append(list(configs))
    async def _restore(path: Path) -> None:
        assert secrets.restore_auth_yaml(path) is True

    async def _clean(lease) -> None:
        pass
    report = await recovery.replay(router_resumer=_resume, auth_restorer=_restore, lease_cleaner=_clean)
    assert report.resumed_configs == ["config-b"] and report.auth_restored is True
    assert secrets.verify_router_api_key(orig) is True
    assert recovery.load().is_dirty() is False


def _daemon_app(tmp_path: Path, settings: SettingsConfig, daemon_token: str = "chs_daemon_fixed"):
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_settings(settings)
    SecretsStore(ws).ensure_daemon_token(daemon_token)
    return create_app(workspace=ws, nvml_backend=make_single_3090_nvml(),
                      config_validator=validate_llama_swap_yaml,
                      start_telemetry=False, start_router_sse=False)


def _mutate(client: TestClient, **kw) -> int:
    return client.post("/api/v1/hf/token", json={"token": "hf_x"}, **kw).status_code


def test_daemon_auth_localhost_tokenless_by_default(tmp_path: Path) -> None:
    with TestClient(_daemon_app(tmp_path, SettingsConfig()), base_url="http://127.0.0.1:8420") as c:
        assert _mutate(c) == 200


def test_daemon_auth_required_when_require_local_auth(tmp_path: Path) -> None:
    with TestClient(_daemon_app(tmp_path, SettingsConfig(require_local_auth=True)),
                    base_url="http://127.0.0.1:8420") as c:
        assert _mutate(c) == 401
        assert _mutate(c, headers={"Authorization": "Bearer "}) == 401
        assert _mutate(c, headers={"Authorization": "Bearer chs_daemon_fixed"}) == 200
        r = c.post("/api/v1/auth/session", json={"token": "chs_daemon_fixed"})
        assert r.status_code == 200
        cookie = r.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "chassis_session=" in cookie
        assert _mutate(c) == 200  # authenticated via HttpOnly session cookie
        assert _mutate(c, headers={"Authorization": "Bearer wrong"}) == 401


def test_daemon_auth_required_when_non_localhost_bind(tmp_path: Path) -> None:
    settings = SettingsConfig(daemon_host="0.0.0.0", lan_enabled=True, allowed_lan_hosts=["192.168.1.50"])
    assert settings.bind_mode == "non-localhost"
    with TestClient(_daemon_app(tmp_path, settings), base_url="http://192.168.1.50:8420") as c:
        assert _mutate(c) == 401
        assert _mutate(c, headers={"Authorization": "Bearer chs_daemon_fixed"}) == 200
        # Session cookie exchange and subsequent cookie-authenticated mutation work on LAN
        r = c.post("/api/v1/auth/session", json={"token": "chs_daemon_fixed"})
        assert r.status_code == 200
        assert _mutate(c) == 200
