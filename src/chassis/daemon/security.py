"""Host header, strict same-origin CSRF, loopback-verified Tailscale identity, and Bearer/plugin scope middleware."""

from __future__ import annotations

import hmac
import ipaddress
from collections.abc import Callable
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from chassis.core.models import SettingsConfig
from chassis.core.secrets import SecretsStore, derive_session_cookie

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
_LOOPBACK_CLIENT_IPS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_PUBLIC_LAN_SPA_EXACT = frozenset(
    {
        "/",
        "/index.html",
        "/favicon.ico",
        "/favicon.svg",
        "/chassis-icon.svg",
        "/manifest.webmanifest",
    }
)


def is_lan_spa_asset(path: str) -> bool:
    """Strict allowlist of static SPA files permitted without auth on allowed LAN hosts."""
    if not path or ".." in path or "\\" in path:
        return False
    return path in _PUBLIC_LAN_SPA_EXACT or path.startswith("/assets/")


def require_scope(request: Request, required_scope: str) -> None:
    """Enforce scoped plugin Bearer permissions; local/admin callers (`scopes=None`) are unrestricted."""
    scopes = request.scope.get("chassis_auth_scopes")
    if scopes is not None and required_scope not in scopes:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin token lacks required permission scope: {required_scope!r}",
        )


def require_admin(request: Request) -> None:
    """FastAPI dependency that denies scoped plugin tokens (`chassis_auth_scopes is not None`)."""
    scopes = request.scope.get("chassis_auth_scopes")
    if scopes is not None:
        raise HTTPException(
            status_code=403,
            detail="Admin privileges required; scoped plugin tokens are not permitted on this endpoint",
        )


require_admin._chassis_auth_classification = ("admin", ())  # type: ignore[attr-defined]


def allow_authenticated(request: Request) -> None:
    """FastAPI dependency explicitly allowing any authenticated caller (admin or plugin)."""
    _ = request


allow_authenticated._chassis_auth_classification = ("authenticated", ())  # type: ignore[attr-defined]


def require_scope_dep(*scopes: str) -> Callable[[Request], None]:
    """Return a FastAPI dependency allowing admin or plugin tokens carrying all `scopes`."""
    required = tuple(scopes)

    def _check(request: Request) -> None:
        token_scopes = request.scope.get("chassis_auth_scopes")
        if token_scopes is None:
            return
        missing = [s for s in required if s not in token_scopes]
        if missing:
            raise HTTPException(
                status_code=403,
                detail=f"Plugin token lacks required permission scope(s): {', '.join(missing)}",
            )

    _check._chassis_auth_classification = ("scopes", required)  # type: ignore[attr-defined]
    return _check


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


def _parse_origin_host_port(origin: str) -> tuple[str, int | None, str]:
    parsed = urlparse(origin.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return "", None, ""
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return host, port, scheme


def _header_value(scope: Scope, target_name: bytes) -> str:
    for key, val in scope.get("headers", ()):
        if key.lower() == target_name:
            return val.decode("latin-1").strip()
    return ""


def _cookie_header_value(scope: Scope) -> str:
    """Join all `Cookie` headers (RFC 9113 allows HTTP/2 clients/proxies to split them)."""
    parts = [
        val.decode("latin-1").strip()
        for key, val in scope.get("headers", ())
        if key.lower() == b"cookie" and val
    ]
    return "; ".join(p for p in parts if p)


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
        configured = (settings.tailscale_hostname or "").strip().lower()
        if not configured:
            return False
        bare = hostname[1:-1] if hostname.startswith("[") and hostname.endswith("]") else hostname
        return bare == configured or hostname == configured

    def _is_host_allowed(self, hostname: str, settings: SettingsConfig) -> bool:
        bare = hostname[1:-1] if hostname.startswith("[") and hostname.endswith("]") else hostname
        if hostname in _LOCAL_HOSTS or bare in _LOCAL_HOSTS:
            return True
        if self._is_tailscale_host(hostname, settings) or self._is_tailscale_host(bare, settings):
            return True
        if settings.lan_enabled:
            configured = {h.strip().lower() for h in settings.allowed_lan_hosts if h.strip()}
            stripped_configured = {
                h[1:-1] if h.startswith("[") and h.endswith("]") else h for h in configured
            }
            if (
                hostname in self.allowed_lan_hosts
                or bare in self.allowed_lan_hosts
                or hostname in configured
                or bare in configured
                or bare in stripped_configured
            ):
                return True
            if not configured and not self.allowed_lan_hosts:
                if hostname.endswith(".local") or bare.endswith(".local"):
                    return True
                try:
                    ip = ipaddress.ip_address(bare)
                    if ip.is_private or ip.is_link_local:
                        return True
                except ValueError:
                    pass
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
        hostname, explicit_host_port = _split_host_port(host_header, default_port=None)
        host_port = explicit_host_port if explicit_host_port is not None else default_port
        if not self._is_host_allowed(hostname, settings):
            await self._reject(scope, receive, send, 403, f"Forbidden Host header: {host_header!r}")
            return

        is_loopback_peer = _client_is_loopback(scope)
        if hostname in _LOCAL_HOSTS and not is_loopback_peer:
            await self._reject(
                scope,
                receive,
                send,
                403,
                f"Loopback Host header {host_header!r} rejected from non-loopback peer",
            )
            return

        # 2. Strict same-origin (host + port) CSRF check on mutating HTTP requests and WebSocket upgrades
        origin = _header_value(scope, b"origin")
        method = str(scope.get("method", "GET")).upper()
        if origin and (scope["type"] == "websocket" or method in _MUTATING_METHODS):
            origin_host, origin_port, origin_scheme = _parse_origin_host_port(origin)
            # Must match exact target host AND port (blocks cross-port localhost:9999 -> :8420 CSRF!)
            same_host = bool(origin_host) and origin_host == hostname
            is_ts_loopback = self._is_tailscale_host(hostname, settings) and is_loopback_peer
            if explicit_host_port is not None:
                same_port = origin_port == explicit_host_port
            elif is_ts_loopback and origin_scheme == "https" and origin_port is not None:
                # Tailscale Serve terminates HTTPS on 443 or a custom HTTPS port and proxies over loopback HTTP
                same_port = True
            else:
                same_port = origin_port == host_port
            if not (same_host and same_port):
                await self._reject(scope, receive, send, 403, f"Forbidden cross-origin request: {origin!r}")
                return

        # 3. Unified authentication (Bearer CHASSIS_ADMIN_TOKEN, scoped plugin Bearer,
        # stateless HMAC chassis_session cookie, or loopback-verified Tailscale Serve identity)
        auth_header = _header_value(scope, b"authorization")
        ts_user = _header_value(scope, b"tailscale-user-login")
        scope["chassis_auth_actor"] = "user"
        scope["chassis_auth_scopes"] = None  # None => full admin access
        scope.setdefault("state", {})["chassis_auth_scopes"] = None

        bearer_token: str | None = None
        if auth_header.lower().startswith("bearer "):
            bearer_token = auth_header[7:].strip()
        elif scope["type"] == "websocket":
            # Headless/non-browser WS clients may pass `chassis-auth.<token>` subprotocol;
            # browser sessions authenticate automatically via the HttpOnly `chassis_session` cookie.
            ws_protos = _header_value(scope, b"sec-websocket-protocol")
            for raw_proto in ws_protos.split(","):
                proto = raw_proto.strip()
                if proto.startswith("chassis-auth.") and len(proto) > len("chassis-auth."):
                    bearer_token = proto[len("chassis-auth.") :]
                    scope["chassis_ws_subprotocol"] = proto
                    break

        path = str(scope.get("path", ""))
        admin_token = self.secrets_store.get_admin_token()
        cookie_token = ""
        for part in _cookie_header_value(scope).split(";"):
            if "=" in part and part.strip().startswith("chassis_session="):
                cookie_token = part.strip().split("=", 1)[1].strip()
                break
        expected_cookie = derive_session_cookie(admin_token) if admin_token else ""
        has_valid_session_cookie = bool(
            expected_cookie and cookie_token and hmac.compare_digest(cookie_token, expected_cookie)
        )

        is_local_request = is_loopback_peer and hostname in _LOCAL_HOSTS
        is_tailscale_identity = (
            self._is_tailscale_host(hostname, settings)
            and bool((settings.tailscale_hostname or "").strip())
            and bool(ts_user)
            and is_loopback_peer
        )
        allow_open_lan = (
            not is_local_request
            and settings.lan_enabled
            and not settings.require_remote_auth
            and not (is_loopback_peer and settings.require_local_auth)
            and not self._is_tailscale_host(hostname, settings)
        )
        auth_required = (
            settings.require_local_auth
            if is_local_request
            else not (is_tailscale_identity or allow_open_lan)
        )

        if bearer_token is not None:
            if admin_token and hmac.compare_digest(bearer_token, admin_token):
                scope["chassis_auth_actor"] = "admin_token"
                scope["chassis_auth_scopes"] = None
                scope["state"]["chassis_auth_scopes"] = None
            elif self.plugin_token_lookup is not None and (
                plugin_match := self.plugin_token_lookup(bearer_token)
            ) is not None:
                if isinstance(plugin_match, tuple) and len(plugin_match) == 2:
                    plugin_actor, plugin_scopes = plugin_match
                else:
                    plugin_actor, plugin_scopes = "plugin", plugin_match
                scope["chassis_auth_actor"] = plugin_actor
                scope["chassis_auth_scopes"] = plugin_scopes
                scope["state"]["chassis_auth_scopes"] = plugin_scopes
            else:
                await self._reject(scope, receive, send, 401, "Invalid Bearer token")
                return
        elif has_valid_session_cookie:
            scope["chassis_auth_actor"] = "session_cookie"
            scope["chassis_auth_scopes"] = None
            scope["state"]["chassis_auth_scopes"] = None
        elif is_tailscale_identity:
            # Tailscale-User-Login is ONLY trusted when delivered from a local loopback
            # Tailscale Serve proxy matching the configured tailnet hostname.
            scope["chassis_auth_actor"] = f"tailscale:{ts_user}"
            scope["chassis_auth_scopes"] = None
            scope["state"]["chassis_auth_scopes"] = None
        elif not auth_required:
            scope["chassis_auth_actor"] = "user" if is_local_request else "lan_open"
            scope["chassis_auth_scopes"] = None
            scope["state"]["chassis_auth_scopes"] = None
        elif (
            scope["type"] == "http"
            and method == "POST"
            and path in {"/api/v1/auth/session", "/api/v1/auth/logout"}
        ):
            # /api/v1/auth/session validates CHASSIS_ADMIN_TOKEN itself; /logout clears the cookie.
            scope["chassis_auth_actor"] = "session_exchange"
            scope["chassis_auth_scopes"] = frozenset()
            scope["state"]["chassis_auth_scopes"] = frozenset()
        elif (
            scope["type"] == "http"
            and method in {"GET", "HEAD"}
            and is_lan_spa_asset(path)
            and (is_local_request or (settings.lan_enabled and not self._is_tailscale_host(hostname, settings)))
        ):
            # Allow only strict static Web SPA bundle assets so the browser can render the login prompt.
            scope["chassis_auth_actor"] = "anonymous_spa"
            scope["chassis_auth_scopes"] = frozenset()
            scope["state"]["chassis_auth_scopes"] = frozenset()
        else:
            detail = (
                "CHASSIS_ADMIN_TOKEN required"
                if is_local_request
                else "Authentication required for remote access"
            )
            await self._reject(scope, receive, send, 401, detail)
            return

        await self.app(scope, receive, send)
