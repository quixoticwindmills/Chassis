"""Host header, strict same-origin CSRF, loopback-verified Tailscale identity, and Bearer/plugin scope middleware."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from chassis.core.models import SettingsConfig
from chassis.core.secrets import SecretsStore

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
_LOOPBACK_CLIENT_IPS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def require_scope(request: Request, required_scope: str) -> None:
    """Enforce scoped plugin Bearer permissions; local/admin callers (`scopes=None`) are unrestricted."""
    scopes = request.scope.get("chassis_auth_scopes")
    if scopes is not None and required_scope not in scopes:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin token lacks required permission scope: {required_scope!r}",
        )


def _split_host_port(host_header: str, *, default_port: int | None = None) -> tuple[str, int | None]:
    raw = host_header.strip().lower()
    if not raw:
        return "", None
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return raw, default_port
        host = raw[: end + 1]
        rest = raw[end + 1 :]
        if rest.startswith(":") and rest[1:].isdigit():
            return host, int(rest[1:])
        return host, default_port
    if ":" in raw:
        host, port_str = raw.rsplit(":", 1)
        if port_str.isdigit():
            return host, int(port_str)
    return raw, default_port


def _parse_origin_host_port(origin: str) -> tuple[str, int | None]:
    parsed = urlparse(origin.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return "", None
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return host, port


def _header_value(scope: Scope, target_name: bytes) -> str:
    for key, val in scope.get("headers", ()):
        if key.lower() == target_name:
            return val.decode("latin-1").strip()
    return ""


def _client_is_loopback(scope: Scope) -> bool:
    client = scope.get("client")
    if not client or not isinstance(client, (tuple, list)):
        return False
    ip = str(client[0]).strip().lower()
    # Starlette TestClient uses "testclient" as synthetic local transport peer
    return ip in _LOOPBACK_CLIENT_IPS or ip == "testclient"


class ControlPlaneSecurityMiddleware:
    """Pure ASGI middleware enforcing Host, strict same-origin CSRF, and authenticated remote access."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings_provider: Callable[[], SettingsConfig],
        secrets_store: SecretsStore,
        allowed_lan_hosts: set[str] | None = None,
        plugin_token_lookup: Callable[[str], set[str] | None] | None = None,
    ) -> None:
        self.app = app
        self.settings_provider = settings_provider
        self.secrets_store = secrets_store
        self.allowed_lan_hosts = {h.lower() for h in (allowed_lan_hosts or set())}
        self.plugin_token_lookup = plugin_token_lookup

    def _is_tailscale_host(self, hostname: str, settings: SettingsConfig) -> bool:
        if not settings.tailscale_enabled:
            return False
        if settings.tailscale_hostname:
            return hostname == settings.tailscale_hostname.strip().lower()
        return hostname.endswith(".ts.net")

    def _is_host_allowed(self, hostname: str, settings: SettingsConfig) -> bool:
        if hostname in _LOCAL_HOSTS:
            return True
        if self._is_tailscale_host(hostname, settings):
            return True
        if settings.lan_enabled:
            configured = {h.strip().lower() for h in settings.allowed_lan_hosts if h.strip()}
            if hostname in self.allowed_lan_hosts or hostname in configured:
                return True
        return False

    async def _reject(self, scope: Scope, receive: Receive, send: Send, status: int, detail: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4403, "reason": detail})
            return
        response = JSONResponse({"detail": detail}, status_code=status)
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        settings = self.settings_provider()

        # 1. Strict Host header check (prevents DNS rebinding attacks against localhost:8420)
        host_header = _header_value(scope, b"host")
        scheme = str(scope.get("scheme", "http")).lower()
        default_port = 443 if scheme in ("https", "wss") else 80
        hostname, host_port = _split_host_port(host_header, default_port=default_port)
        if not self._is_host_allowed(hostname, settings):
            await self._reject(scope, receive, send, 403, f"Forbidden Host header: {host_header!r}")
            return

        # 2. Strict same-origin (host + port) CSRF check on mutating HTTP requests and WebSocket upgrades
        origin = _header_value(scope, b"origin")
        method = str(scope.get("method", "GET")).upper()
        if origin and (scope["type"] == "websocket" or method in _MUTATING_METHODS):
            origin_host, origin_port = _parse_origin_host_port(origin)
            # Must match exact target host AND port (blocks cross-port localhost:9999 -> :8420 CSRF!)
            # Note: Tailscale Serve HTTPS (:443) forwards Host=<ts-host> (default 443 when origin is https)
            same_host = bool(origin_host) and origin_host == hostname
            same_port = origin_port == host_port or (
                self._is_tailscale_host(hostname, settings) and origin_port == 443 and host_port in (80, 443)
            )
            if not (same_host and same_port):
                await self._reject(scope, receive, send, 403, f"Forbidden cross-origin request: {origin!r}")
                return

        # 3. Authentication (Bearer token, WS subprotocol token, or loopback-verified Tailscale Serve identity)
        auth_header = _header_value(scope, b"authorization")
        ts_user = _header_value(scope, b"tailscale-user-login")
        scope["chassis_auth_actor"] = "user"
        scope["chassis_auth_scopes"] = None  # None => full local admin access

        bearer_token: str | None = None
        if auth_header.lower().startswith("bearer "):
            bearer_token = auth_header[7:].strip()
        elif scope["type"] == "websocket":
            # Browsers cannot set custom Authorization headers on WebSocket; accept `chassis-auth.<token>` subprotocol
            ws_protos = _header_value(scope, b"sec-websocket-protocol")
            for raw_proto in ws_protos.split(","):
                proto = raw_proto.strip()
                if proto.startswith("chassis-auth.") and len(proto) > len("chassis-auth."):
                    bearer_token = proto[len("chassis-auth.") :]
                    scope["chassis_ws_subprotocol"] = proto
                    break

        if bearer_token is not None:
            admin_token = self.secrets_store.get_secret("CHASSIS_ADMIN_TOKEN")
            if admin_token and hmac.compare_digest(bearer_token, admin_token):
                scope["chassis_auth_actor"] = "admin_token"
                scope["chassis_auth_scopes"] = None
            elif self.plugin_token_lookup is not None and (
                plugin_scopes := self.plugin_token_lookup(bearer_token)
            ) is not None:
                scope["chassis_auth_actor"] = "plugin"
                scope["chassis_auth_scopes"] = plugin_scopes
            else:
                await self._reject(scope, receive, send, 401, "Invalid Bearer token")
                return
        elif hostname not in _LOCAL_HOSTS:
            path = str(scope.get("path", ""))
            is_lan_spa_asset = (
                settings.lan_enabled
                and not self._is_tailscale_host(hostname, settings)
                and scope["type"] == "http"
                and method in {"GET", "HEAD"}
                and bool(path)
                and not path.startswith("/api/")
                and not path.startswith("/plugins/")
            )
            # Tailscale-User-Login is ONLY trusted when delivered from a local loopback Tailscale Serve proxy
            # matching the configured tailnet hostname!
            if (
                self._is_tailscale_host(hostname, settings)
                and ts_user
                and _client_is_loopback(scope)
            ):
                scope["chassis_auth_actor"] = f"tailscale:{ts_user}"
            elif is_lan_spa_asset:
                # Allow the static Web SPA bundle to load on allowed LAN hosts so the UI can prompt for Bearer auth
                scope["chassis_auth_actor"] = "anonymous_spa"
            else:
                await self._reject(scope, receive, send, 401, "Authentication required for remote access")
                return

        await self.app(scope, receive, send)
