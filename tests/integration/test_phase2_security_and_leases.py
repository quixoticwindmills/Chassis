"""Phase 2 integration: lease admin-token preservation, Option B daemon auth, crash replay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    RolesConfig,
    RunConfig,
    SettingsConfig,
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
        # Valid CHASSIS_ADMIN_TOKEN Bearer header is also always accepted on open localhost
        assert _mutate(c, headers={"Authorization": "Bearer chs_daemon_fixed"}) == 200
        assert _mutate(c, headers={"Authorization": "Bearer wrong"}) == 401


def test_daemon_auth_required_when_require_local_auth(tmp_path: Path) -> None:
    with TestClient(_daemon_app(tmp_path, SettingsConfig(require_local_auth=True)),
                    base_url="http://127.0.0.1:8420") as c:
        # Both GET and mutating /api/v1/* endpoints require auth when require_local_auth=True
        assert c.get("/api/v1/settings").status_code == 401
        assert c.get("/api/v1/health").status_code == 401
        assert _mutate(c) == 401
        assert _mutate(c, headers={"Authorization": "Bearer "}) == 401
        assert c.get("/api/v1/settings", headers={"Authorization": "Bearer chs_daemon_fixed"}).status_code == 200
        assert _mutate(c, headers={"Authorization": "Bearer chs_daemon_fixed"}) == 200

        # Exchange CHASSIS_ADMIN_TOKEN for a stateless HttpOnly HMAC cookie (never the raw token)
        r = c.post("/api/v1/auth/session", json={"token": "chs_daemon_fixed"})
        assert r.status_code == 200
        cookie = r.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "chassis_session=chs_sess_" in cookie
        assert "chs_daemon_fixed" not in cookie
        assert c.get("/api/v1/settings").status_code == 200
        assert _mutate(c) == 200  # authenticated via HttpOnly HMAC session cookie
        assert _mutate(c, headers={"Authorization": "Bearer wrong"}) == 401

        # Rotating CHASSIS_ADMIN_TOKEN via session cookie refreshes caller's cookie & invalidates old token
        rot = c.put("/api/v1/network/admin-token", json={"generate": True})
        assert rot.status_code == 200
        new_token = rot.json()["token"]
        assert new_token and new_token.startswith("chs_admin_") and new_token != "chs_daemon_fixed"
        assert c.get("/api/v1/settings").status_code == 200  # refreshed session cookie still works
        assert c.get("/api/v1/settings", headers={"Authorization": "Bearer chs_daemon_fixed"}).status_code == 401
        assert c.get("/api/v1/settings", headers={"Authorization": f"Bearer {new_token}"}).status_code == 200

        # Clearing admin token is disallowed (policy toggles control auth)
        assert c.put("/api/v1/network/admin-token", json={"clear": True}).status_code == 400

        # Logout clears the session cookie
        out = c.post("/api/v1/auth/logout")
        assert out.status_code == 200
        assert c.get("/api/v1/settings").status_code == 401

        # X-Forwarded-Proto: https from loopback proxy sets Secure flag on session cookie
        r_https = c.post(
            "/api/v1/auth/session",
            json={"token": new_token},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert r_https.status_code == 200
        assert "Secure" in r_https.headers["set-cookie"]


@pytest.mark.asyncio
async def test_middleware_accepts_split_http2_cookie_headers(tmp_path: Path) -> None:
    from chassis.core.secrets import derive_session_cookie
    from chassis.daemon.security import ControlPlaneSecurityMiddleware

    ws = Workspace(tmp_path / "split-cookie-ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)
    token = secrets.ensure_admin_token("chs_admin_split_test")
    expected_cookie = derive_session_cookie(token)
    settings = SettingsConfig(require_local_auth=True)
    reached = False

    async def ok_app(scope, receive, send):
        nonlocal reached
        reached = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = ControlPlaneSecurityMiddleware(ok_app, settings_provider=lambda: settings, secrets_store=secrets)
    status_box: list[int] = []

    async def send(msg):
        if msg["type"] == "http.response.start":
            status_box.append(msg["status"])

    scope = {
        "type": "http",
        "method": "GET",
        "scheme": "http",
        "path": "/api/v1/settings",
        "headers": [
            (b"host", b"127.0.0.1:8420"),
            (b"cookie", b"other=1"),
            (b"cookie", f"chassis_session={expected_cookie}".encode()),
        ],
        "client": ("127.0.0.1", 55555),
    }
    await mw(scope, lambda: None, send)
    assert status_box == [200]
    assert reached is True


def test_legacy_daemon_token_migrates_to_admin_token(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "legacy-ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)
    secrets.set_secret("CHASSIS_DAEMON_TOKEN", "chs_daemon_legacy_123")
    assert secrets.get_admin_token() == "chs_daemon_legacy_123"
    migrated = secrets.ensure_admin_token()
    assert migrated == "chs_daemon_legacy_123"
    assert secrets.get_secret("CHASSIS_ADMIN_TOKEN") == "chs_daemon_legacy_123"
    assert secrets.get_secret("CHASSIS_DAEMON_TOKEN") is None


def test_daemon_auth_open_lan_by_default_and_required_when_enabled(tmp_path: Path) -> None:
    # Remote auth is off by default when LAN is enabled
    open_settings = SettingsConfig(daemon_host="0.0.0.0", lan_enabled=True, allowed_lan_hosts=["192.168.1.50"])
    assert open_settings.require_remote_auth is False
    assert open_settings.bind_mode == "non-localhost"
    with TestClient(_daemon_app(tmp_path / "open", open_settings), base_url="http://192.168.1.50:8420") as c_open:
        assert c_open.get("/api/v1/settings").status_code == 200
        assert _mutate(c_open) == 200

    # When require_remote_auth=True, remote LAN requests require CHASSIS_ADMIN_TOKEN or session cookie
    protected_settings = SettingsConfig(
        daemon_host="0.0.0.0",
        lan_enabled=True,
        require_remote_auth=True,
        allowed_lan_hosts=["192.168.1.50"],
    )
    with TestClient(_daemon_app(tmp_path / "protected", protected_settings), base_url="http://192.168.1.50:8420") as c:
        assert c.get("/api/v1/settings").status_code == 401
        assert c.get("/api/v1/network/admin-token").status_code == 401
        assert _mutate(c) == 401
        assert _mutate(c, headers={"Authorization": "Bearer chs_daemon_fixed"}) == 200
        # Session cookie exchange and subsequent cookie-authenticated reads & mutations work on LAN
        r = c.post("/api/v1/auth/session", json={"token": "chs_daemon_fixed"})
        assert r.status_code == 200
        assert "chassis_session=chs_sess_" in r.headers["set-cookie"]
        assert c.get("/api/v1/settings").status_code == 200
        assert _mutate(c) == 200
        # Authenticated admin can reveal/copy CHASSIS_ADMIN_TOKEN via GET /api/v1/network/admin-token
        tok_res = c.get("/api/v1/network/admin-token")
        assert tok_res.status_code == 200
        assert tok_res.json() == {"admin_token_configured": True, "token": "chs_daemon_fixed"}


def test_enabling_local_auth_auto_mints_browser_session_cookie_and_plugin_cannot_read_admin_token(
    tmp_path: Path,
) -> None:
    app = _daemon_app(tmp_path, SettingsConfig(require_local_auth=False))
    app.state.chassis.plugin_tokens["chs_plug_readonly"] = {"configs:read"}
    with TestClient(app, base_url="http://127.0.0.1:8420") as c:
        # Scoped plugin token is blocked from revealing CHASSIS_ADMIN_TOKEN
        plug_res = c.get(
            "/api/v1/network/admin-token",
            headers={"Authorization": "Bearer chs_plug_readonly"},
        )
        assert plug_res.status_code == 403

        # Toggling require_local_auth=True from open localhost upgrades the browser tab to an HttpOnly session
        cur = c.get("/api/v1/settings").json()
        cur["require_local_auth"] = True
        saved = c.put("/api/v1/settings", json=cur)
        assert saved.status_code == 200
        assert "chassis_session=chs_sess_" in saved.headers.get("set-cookie", "")
        assert c.get("/api/v1/settings").status_code == 200
        assert c.get("/api/v1/network/admin-token").json()["token"] == "chs_daemon_fixed"

        # Logout delete-cookie includes matching HttpOnly/SameSite/Secure attributes under HTTPS proxy
        out = c.post("/api/v1/auth/logout", headers={"X-Forwarded-Proto": "https"})
        assert out.status_code == 200
        del_cookie = out.headers.get("set-cookie", "")
        assert "HttpOnly" in del_cookie and "SameSite=strict" in del_cookie and "Secure" in del_cookie


def test_open_lan_cannot_reveal_admin_token_and_localhost_enabling_remote_auth_does_not_mint_cookie(
    tmp_path: Path,
) -> None:
    open_lan_settings = SettingsConfig(
        daemon_host="0.0.0.0",
        lan_enabled=True,
        require_remote_auth=False,
        require_local_auth=False,
        allowed_lan_hosts=["192.168.1.50"],
    )
    # 1. Remote unauthenticated LAN caller (actor='lan_open') is blocked from reading plaintext CHASSIS_ADMIN_TOKEN
    with TestClient(_daemon_app(tmp_path / "open-lan", open_lan_settings), base_url="http://192.168.1.50:8420") as lan_client:
        res = lan_client.get("/api/v1/network/admin-token")
        assert res.status_code == 403
        assert "open LAN" in res.json()["detail"]

    # 2. Localhost caller (actor='user') enabling require_remote_auth does NOT get a spurious localhost session cookie
    with TestClient(_daemon_app(tmp_path / "open-lan-local", open_lan_settings), base_url="http://127.0.0.1:8420") as local_client:
        cur = local_client.get("/api/v1/settings").json()
        cur["require_remote_auth"] = True
        saved = local_client.put("/api/v1/settings", json=cur)
        assert saved.status_code == 200
        assert "chassis_session=" not in saved.headers.get("set-cookie", "")

    # 3. Reset to open LAN and verify remote LAN caller enabling require_remote_auth DOES get a session cookie
    app2 = _daemon_app(tmp_path / "open-lan-upgrade", open_lan_settings)
    with TestClient(app2, base_url="http://192.168.1.50:8420") as lan_client:
        cur = lan_client.get("/api/v1/settings").json()
        cur["require_remote_auth"] = True
        saved = lan_client.put("/api/v1/settings", json=cur)
        assert saved.status_code == 200
        assert "chassis_session=chs_sess_" in saved.headers.get("set-cookie", "")
        # Now authenticated via session_cookie, revealing admin token succeeds
        assert lan_client.get("/api/v1/network/admin-token").status_code == 200
