"""Integration tests for Phase 1.1 & 1.2: LAN auth, OpenAPI protection, Tailscale custom ports, default-deny plugin scopes, route audit, and secrets.env hardening."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    PluginManifest,
    PluginRuntimeConfig,
    PluginUiConfig,
    SettingsConfig,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.daemon.security import ControlPlaneSecurityMiddleware, is_lan_spa_asset
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml


@pytest.mark.asyncio
async def test_spoofed_localhost_host_from_non_loopback_peer_rejected(tmp_path: Path) -> None:
    """Non-loopback peer sending Host: localhost:8420 MUST be rejected with 403 (never granted admin)."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    settings = SettingsConfig(
        lan_enabled=True,
        require_remote_auth=True,
        allowed_lan_hosts=["192.168.1.50"],
    )
    secrets = SecretsStore(ws)

    called = False

    async def inner_app(scope, receive, send):
        nonlocal called
        called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = ControlPlaneSecurityMiddleware(
        inner_app,
        settings_provider=lambda: settings,
        secrets_store=secrets,
    )

    async def _call(
        host: str,
        client_ip: str,
        *,
        path: str = "/api/v1/health",
        method: str = "GET",
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> int:
        status_box: list[int] = []

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status_box.append(msg["status"])

        headers = [(b"host", host.encode())]
        if extra_headers:
            headers.extend(extra_headers)
        scope = {
            "type": "http",
            "method": method,
            "scheme": "http",
            "path": path,
            "client": (client_ip, 54321),
            "headers": headers,
        }
        await mw(scope, lambda: None, _send)  # type: ignore[arg-type]
        return status_box[0]

    # Spoofed localhost Host from LAN IP -> 403 Forbidden
    assert await _call("localhost:8420", "192.168.1.50") == 403
    assert await _call("127.0.0.1:8420", "192.168.1.50") == 403
    assert called is False

    # OpenAPI / docs / redoc on allowed LAN host without token -> 401
    for docs_path in ("/openapi.json", "/docs", "/redoc", "/api/v1/health", "/plugins/foo"):
        assert await _call("192.168.1.50:8420", "192.168.1.50", path=docs_path) == 401

    # Strict LAN SPA allowlist permits only static assets
    assert is_lan_spa_asset("/") is True
    assert is_lan_spa_asset("/index.html") is True
    assert is_lan_spa_asset("/assets/app.js") is True
    assert is_lan_spa_asset("/openapi.json") is False
    assert is_lan_spa_asset("/docs") is False
    assert is_lan_spa_asset("/redoc") is False
    assert is_lan_spa_asset("/api/v1/health") is False
    assert is_lan_spa_asset("/plugins/chariot/") is False

    # True loopback peer with localhost Host succeeds
    assert await _call("localhost:8420", "127.0.0.1") == 200
    assert called is True


@pytest.mark.asyncio
async def test_tailscale_custom_https_port_csrf_allowed(tmp_path: Path) -> None:
    """Tailscale Serve on custom HTTPS port (e.g. :8443) with matching Origin succeeds."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    settings = SettingsConfig(
        tailscale_enabled=True,
        tailscale_hostname="rig.ts.net",
    )
    secrets = SecretsStore(ws)

    async def inner_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = ControlPlaneSecurityMiddleware(
        inner_app,
        settings_provider=lambda: settings,
        secrets_store=secrets,
    )

    async def _post(host: str, origin: str, client_ip: str = "127.0.0.1") -> int:
        status_box: list[int] = []

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status_box.append(msg["status"])

        scope = {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/hardware/rescan",
            "client": (client_ip, 54321),
            "headers": [
                (b"host", host.encode()),
                (b"origin", origin.encode()),
                (b"tailscale-user-login", b"alice@example.com"),
            ],
        }
        await mw(scope, lambda: None, _send)  # type: ignore[arg-type]
        return status_box[0]

    # Explicit matching custom port
    assert await _post("rig.ts.net:8443", "https://rig.ts.net:8443") == 200
    # Tailscale Serve proxying HTTPS :8443 with Host: rig.ts.net (no explicit port)
    assert await _post("rig.ts.net", "https://rig.ts.net:8443") == 200
    # Mismatched explicit port still blocked
    assert await _post("rig.ts.net:8443", "https://rig.ts.net:9999") == 403
    # Different host still blocked
    assert await _post("rig.ts.net:8443", "https://evil.ts.net:8443") == 403


def test_plugin_default_deny_secrets_injection_and_ws_scope(tmp_path: Path) -> None:
    """Plugin tokens are denied by default on admin routes, WS enforces telemetry:stream, and secrets.env rejects newlines."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    ConfigStore(ws).save_settings(SettingsConfig())
    secrets = SecretsStore(ws)

    # SecretsStore rejects newlines, NUL, and bad env keys
    with pytest.raises(ValueError, match="newlines or NUL"):
        secrets.set_secret("HF_TOKEN", "abc\nCHASSIS_ADMIN_TOKEN=pwn")
    with pytest.raises(ValueError, match="newlines or NUL"):
        secrets.set_secret("HF_TOKEN", "abc\rdef")
    with pytest.raises(ValueError, match="newlines or NUL"):
        secrets.set_secret("HF_TOKEN", "abc\x00def")
    with pytest.raises(ValueError, match="Invalid secret key"):
        secrets.set_secret("bad-key", "val")

    # Constant-time router API key check works
    raw_key, _ = secrets.add_router_api_key("chs_test_key_123")
    assert secrets.verify_router_api_key(raw_key) is True
    assert secrets.verify_router_api_key("chs_wrong_key") is False

    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # Install a plugin with ONLY telemetry:stream scope
        stream_plugin = PluginManifest(
            id="stream-only",
            name="Stream Only",
            version="1.0.0",
            ui=PluginUiConfig(tab_label="Stream", route="/plugins/stream-only/"),
            runtime=PluginRuntimeConfig(upstream_url="http://127.0.0.1:9123"),
            permissions=["telemetry:stream"],
        )
        r = client.post("/api/v1/plugins", json=stream_plugin.model_dump(mode="json"))
        assert r.status_code == 201
        stream_token = r.json()["token"]
        h_stream = {"Authorization": f"Bearer {stream_token}"}

        # Install a plugin with ONLY configs:read scope (NO telemetry:stream)
        slots_plugin = PluginManifest(
            id="configs-only",
            name="Configs Only",
            version="1.0.0",
            ui=PluginUiConfig(tab_label="Configs", route="/plugins/configs-only/"),
            runtime=PluginRuntimeConfig(upstream_url="http://127.0.0.1:9124"),
            permissions=["configs:read"],
        )
        r2 = client.post("/api/v1/plugins", json=slots_plugin.model_dump(mode="json"))
        assert r2.status_code == 201
        slots_token = r2.json()["token"]

        # Admin routes MUST return 403 for stream-only plugin token
        assert client.post("/api/v1/hf/token", headers=h_stream, json={"token": "hf_x"}).status_code == 403
        assert (
            client.post(
                "/api/v1/updates/llama-swap/assess",
                headers=h_stream,
                json={"candidate_version": "1", "source": "x", "binary_relpath": "llama-swap"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/power/apply",
                headers=h_stream,
                json={"limits_w": {"0000:09:00.0": 250}},
            ).status_code
            == 403
        )
        assert client.delete("/api/v1/configs/some-config", headers=h_stream).status_code == 403
        assert client.get("/api/v1/settings", headers=h_stream).status_code == 403
        assert client.get("/api/v1/hardware", headers=h_stream).status_code == 403
        assert client.get("/api/v1/engines", headers=h_stream).status_code == 403
        assert client.get("/api/v1/router/status", headers=h_stream).status_code == 403
        assert client.get("/api/v1/plugins", headers=h_stream).status_code == 403

        # Admin calling POST /api/v1/hf/token with newline injection gets 400
        bad_hf = client.post("/api/v1/hf/token", json={"token": "hf_ok\nCHASSIS_ADMIN_TOKEN=pwn"})
        assert bad_hf.status_code == 400

        # WS /api/v1/stream: configs-only token (missing telemetry:stream) MUST be rejected with 4403
        with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "127.0.0.1:8420"},
            subprotocols=[f"chassis-auth.{slots_token}"],
        ):
            pass
        assert exc_info.value.code == 4403
        assert "telemetry:stream" in (exc_info.value.reason or "")

        # WS /api/v1/stream: stream-only token (has telemetry:stream) succeeds
        with client.websocket_connect(
            "/api/v1/stream",
            headers={"Host": "127.0.0.1:8420"},
            subprotocols=[f"chassis-auth.{stream_token}"],
        ) as ws_conn:
            hello = ws_conn.receive_json()
            assert hello["type"] == "hello"


def test_all_registered_routes_have_explicit_auth_classification(tmp_path: Path) -> None:
    """Route-audit gate: ZERO FastAPI API/WebSocket routes may lack explicit auth classification."""
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    def _walk_routes(routes, inherited_deps=()):
        for r in routes:
            if isinstance(r, (APIRoute, APIWebSocketRoute)):
                yield r, inherited_deps
            elif hasattr(r, "original_router"):
                rdeps = tuple(getattr(r.original_router, "dependencies", ()))
                yield from _walk_routes(r.original_router.routes, inherited_deps + rdeps)
            elif hasattr(r, "routes"):
                yield from _walk_routes(r.routes, inherited_deps)

    unclassified: list[str] = []
    audited_count = 0
    for route, inherited_deps in _walk_routes(app.routes):
        if isinstance(route, APIRoute):
            if route.path in {"/{full_path:path}", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}:
                continue
            audited_count += 1
            all_deps = [dep.call for dep in route.dependant.dependencies] + [
                dep.dependency for dep in inherited_deps
            ]
            has_cls = any(
                getattr(call, "_chassis_auth_classification", None) is not None
                for call in all_deps
            )
            if not has_cls:
                unclassified.append(f"HTTP {sorted(route.methods)} {route.path}")
        elif isinstance(route, APIWebSocketRoute):
            audited_count += 1
            if getattr(route.endpoint, "_chassis_auth_classification", None) is None:
                unclassified.append(f"WS {route.path}")

    assert audited_count >= 90, f"Expected to audit all registered API routes, got {audited_count}"
    assert unclassified == [], f"Found unclassified routes lacking auth dependencies: {unclassified}"


@pytest.mark.asyncio
async def test_ipv6_private_lan_host_allowed_and_unconfigured_tailscale_not_trusted(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)

    async def inner_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def _call(settings, host, client_ip, *, ts_user=None):
        mw = ControlPlaneSecurityMiddleware(inner_app, settings_provider=lambda: settings, secrets_store=secrets)
        status_box: list[int] = []

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status_box.append(msg["status"])

        headers = [(b"host", host.encode())]
        if ts_user:
            headers.append((b"tailscale-user-login", ts_user.encode()))
        scope = {"type": "http", "method": "GET", "scheme": "http", "path": "/api/v1/health",
                 "client": (client_ip, 54321), "headers": headers}
        await mw(scope, lambda: None, _send)  # type: ignore[arg-type]
        return status_box[0]

    lan = SettingsConfig(lan_enabled=True, require_remote_auth=False)
    assert await _call(lan, "[fd00::1]:8420", "fd00::1") == 200
    assert await _call(lan, "[fe80::1]:8420", "fe80::1") == 200
    assert await _call(lan, "[2606:4700::1]:8420", "2606:4700::1") == 403
    # Unconfigured tailscale_hostname: arbitrary .ts.net + spoofed identity must not bypass auth
    unconf = SettingsConfig(tailscale_enabled=True, tailscale_hostname="", require_remote_auth=True)
    assert await _call(unconf, "anything.ts.net:8420", "127.0.0.1", ts_user="alice@x") == 403
    # Configured but mismatched hostname
    conf = SettingsConfig(tailscale_enabled=True, tailscale_hostname="rig.ts.net", require_remote_auth=True)
    assert await _call(conf, "evil.ts.net:8420", "127.0.0.1", ts_user="alice@x") == 403
    assert await _call(conf, "rig.ts.net:8420", "127.0.0.1", ts_user="alice@x") == 200
    # require_local_auth: loopback peer with LAN Host must not bypass via allow_open_lan
    local_auth = SettingsConfig(lan_enabled=True, require_local_auth=True, require_remote_auth=False,
                                allowed_lan_hosts=["10.0.0.1"])
    assert await _call(local_auth, "10.0.0.1:8420", "127.0.0.1") == 401
    assert await _call(local_auth, "10.0.0.1:8420", "10.0.0.1") == 200
    # Without require_local_auth, loopback peer (incl. TestClient) with LAN Host stays open
    open_lan = SettingsConfig(lan_enabled=True, require_local_auth=False, require_remote_auth=False,
                              allowed_lan_hosts=["10.0.0.1"])
    assert await _call(open_lan, "10.0.0.1:8420", "testclient") == 200


def _lan_app(tmp_path: Path, settings: SettingsConfig):
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    ConfigStore(ws).save_settings(settings)
    SecretsStore(ws).ensure_daemon_token("chs_fixed")
    return create_app(workspace=ws, nvml_backend=make_single_3090_nvml(),
                      config_validator=validate_llama_swap_yaml, start_telemetry=False, start_router_sse=False)


def test_lan_open_cannot_put_admin_token_and_settings_mints_no_cookie(tmp_path: Path) -> None:
    settings = SettingsConfig(lan_enabled=True, require_remote_auth=False, require_local_auth=False,
                              allowed_lan_hosts=["192.168.1.50"])
    with TestClient(_lan_app(tmp_path, settings), base_url="http://192.168.1.50:8420") as c:
        assert c.put("/api/v1/network/admin-token", json={"generate": True}).status_code == 403
        cur = c.get("/api/v1/settings").json()
        cur["require_remote_auth"] = True
        saved = c.put("/api/v1/settings", json=cur)
        assert saved.status_code == 200
        assert "chassis_session=" not in saved.headers.get("set-cookie", "")
