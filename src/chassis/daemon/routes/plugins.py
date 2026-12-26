"""Plugin discovery, installation, and scoped streaming reverse proxy (`/plugins/<id>/*`)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from chassis.core.models import PluginManifest
from chassis.daemon.security import require_admin
from chassis.ecosystem.plugins import validate_plugin_upstream_url

router = APIRouter(tags=["plugins"], dependencies=[Depends(require_admin)])

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)

_STRIP_REQ_HEADERS = _HOP_BY_HOP | frozenset(
    {
        "authorization",
        "cookie",
        "x-api-key",
    }
)

_STRIP_RESP_HEADERS = _HOP_BY_HOP | frozenset(
    {
        "content-length",
        "set-cookie",
    }
)


def _is_cross_origin_redirect(location: str) -> bool:
    raw = location.strip()
    if raw.startswith("//"):
        return True
    parsed = urlparse(raw)
    return bool(parsed.scheme or parsed.netloc)


@router.get("/api/v1/plugins")
async def list_plugins(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return {
        "plugins": [p.ui_descriptor() for p in state.plugin_manager.list_plugins()],
    }


@router.post("/api/v1/plugins", status_code=201)
async def install_plugin(manifest: PluginManifest, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    settings = state.config_store.load_settings()
    try:
        loaded = state.plugin_manager.register_manifest(
            manifest,
            persist=True,
            daemon_port=settings.daemon_port,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "plugin": loaded.ui_descriptor(),
        "token": loaded.token,
    }


@router.delete("/api/v1/plugins/{plugin_id}")
async def uninstall_plugin(plugin_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    removed = state.plugin_manager.uninstall(plugin_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Plugin {plugin_id!r} not found")
    return {"deleted": True, "plugin_id": plugin_id}


async def _proxy_plugin_request(plugin_id: str, subpath: str, request: Request) -> Response:
    """Streaming reverse proxy for first-party plugins injecting scoped token + theme variables."""
    state = request.app.state.chassis
    loaded = state.plugin_manager.get(plugin_id)
    if loaded is None:
        raise HTTPException(status_code=404, detail=f"Plugin {plugin_id!r} not registered")
    if loaded.manifest.ui.mount_mode != "proxy_first_party":
        raise HTTPException(
            status_code=403,
            detail=f"Plugin {plugin_id!r} uses sandboxed_iframe mount_mode and cannot be reverse-proxied",
        )
    upstream = loaded.manifest.runtime.upstream_url
    if not upstream:
        raise HTTPException(status_code=503, detail=f"Plugin {plugin_id!r} has no upstream_url")

    settings = state.config_store.load_settings()
    try:
        validated_upstream = validate_plugin_upstream_url(
            upstream, daemon_port=settings.daemon_port
        )
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    clean_sub = subpath.lstrip("/")
    target_url = f"{validated_upstream.rstrip('/')}/{clean_sub}" if clean_sub else validated_upstream.rstrip("/") + "/"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    fwd_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _STRIP_REQ_HEADERS and not k.lower().startswith("tailscale-")
    }
    fwd_headers["X-Chassis-Plugin-Id"] = plugin_id
    fwd_headers["X-Chassis-Plugin-Token"] = loaded.token
    fwd_headers["X-Chassis-Theme"] = settings.ui_theme

    client = state.plugin_http_client
    has_body = request.method.upper() not in {"GET", "HEAD", "OPTIONS"}
    req = client.build_request(
        method=request.method,
        url=target_url,
        headers=fwd_headers,
        content=request.stream() if has_body else None,
    )
    try:
        upstream_resp = await client.send(req, stream=True)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Plugin upstream unreachable: {exc}") from exc

    resp_headers: dict[str, str] = {}
    for k, v in upstream_resp.headers.items():
        kl = k.lower()
        if kl in _STRIP_RESP_HEADERS:
            continue
        if kl == "location" and _is_cross_origin_redirect(v):
            continue
        resp_headers[k] = v

    async def _iter_stream():
        try:
            async for chunk in upstream_resp.aiter_bytes():
                yield chunk
        finally:
            await upstream_resp.aclose()

    return StreamingResponse(
        _iter_stream(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
    )


@router.api_route(
    "/plugins/{plugin_id}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_first_party_plugin_root(plugin_id: str, request: Request) -> Response:
    return await _proxy_plugin_request(plugin_id, "", request)


@router.api_route(
    "/plugins/{plugin_id}/{subpath:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_first_party_plugin(plugin_id: str, subpath: str, request: Request) -> Response:
    return await _proxy_plugin_request(plugin_id, subpath, request)
