"""Host header, CSRF Origin, Tailscale identity, and Bearer/plugin scope security middleware."""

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
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def require_scope(request: Request, required_scope: str) -> None:
    """Enforce scoped plugin Bearer permissions; local/admin callers (`scopes=None`) are unrestricted."""
    scopes = request.scope.get("chassis_auth_scopes")
    if scopes is not None and required_scope not in scopes:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin token lacks required permission scope: {required_scope!r}",
        )


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[: end + 1] if end != -1 else raw
    return raw.split(":", 1)[0]


def _header_value(scope: Scope, target_name: bytes) -> str:
    for key, val in scope.get("headers", ()):
        if key.lower() == target_name:
            return val.decode("latin-1").strip()
    return ""


class ControlPlaneSecurityMiddleware:
    """Pure ASGI middleware enforcing Host, CSRF Origin, and remote auth boundaries."""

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

    def _is_host_allowed(self, hostname: str, settings: SettingsConfig) -> bool:
        if hostname in _LOCAL_HOSTS:
            return True
        if settings.tailscale_enabled and hostname.endswith(".ts.net"):
            return True
        return bool(settings.lan_enabled and hostname in self.allowed_lan_hosts)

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
        hostname = _extract_hostname(host_header)
        if not self._is_host_allowed(hostname, settings):
            await self._reject(scope, receive, send, 403, f"Forbidden Host header: {host_header!r}")
            return

        # 2. Strict CSRF Origin check on mutating HTTP requests and WebSocket upgrades
        origin = _header_value(scope, b"origin")
        method = str(scope.get("method", "GET")).upper()
        if origin and (scope["type"] == "websocket" or method in _MUTATING_METHODS):
            parsed = urlparse(origin)
            origin_host = (parsed.hostname or "").lower()
            if parsed.hostname and ":" in parsed.hostname:
                origin_host = f"[{origin_host}]"
            if not origin_host or not self._is_host_allowed(origin_host, settings):
                await self._reject(scope, receive, send, 403, f"Forbidden cross-origin request: {origin!r}")
                return

        # 3. Remote authentication (non-local host OR explicit Bearer token verification)
        auth_header = _header_value(scope, b"authorization")
        ts_user = _header_value(scope, b"tailscale-user-login")
        scope["chassis_auth_actor"] = "user"
        scope["chassis_auth_scopes"] = None  # None => full local admin access

        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            admin_token = self.secrets_store.get_secret("CHASSIS_ADMIN_TOKEN")
            if admin_token and hmac.compare_digest(token, admin_token):
                scope["chassis_auth_actor"] = "admin_token"
                scope["chassis_auth_scopes"] = None
            elif self.plugin_token_lookup is not None and (
                plugin_scopes := self.plugin_token_lookup(token)
            ) is not None:
                scope["chassis_auth_actor"] = "plugin"
                scope["chassis_auth_scopes"] = plugin_scopes
            else:
                await self._reject(scope, receive, send, 401, "Invalid Bearer token")
                return
        elif hostname not in _LOCAL_HOSTS:
            if settings.tailscale_enabled and ts_user:
                scope["chassis_auth_actor"] = f"tailscale:{ts_user}"
            else:
                await self._reject(scope, receive, send, 401, "Authentication required for remote access")
                return

        await self.app(scope, receive, send)
