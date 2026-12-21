"""Plugin discovery, installation, and scoped streaming reverse proxy (`/plugins/<id>/*`)."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from chassis.core.models import PluginManifest

router = APIRouter(tags=["plugins"])

_HOP_BY_HOP = {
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


@router.get("/api/v1/plugins")
async def list_plugins(request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    return {
        "plugins": [p.ui_descriptor() for p in state.plugin_manager.list_plugins()],
    }


@router.post("/api/v1/plugins", status_code=201)
async def install_plugin(manifest: PluginManifest, request: Request) -> dict[str, Any]:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot install other plugins")
    state = request.app.state.chassis
    try:
        loaded = state.plugin_manager.register_manifest(manifest, persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "plugin": loaded.ui_descriptor(),
        "token": loaded.token,
    }


@router.delete("/api/v1/plugins/{plugin_id}")
async def uninstall_plugin(plugin_id: str, request: Request) -> dict[str, Any]:
    if request.scope.get("chassis_auth_scopes") is not None:
        raise HTTPException(status_code=403, detail="Plugins cannot uninstall plugins")
    state = request.app.state.chassis
    removed = state.plugin_manager.uninstall(plugin_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Plugin {plugin_id!r} not found")
    return {"deleted": True, "plugin_id": plugin_id}


@router.api_route(
    "/plugins/{plugin_id}/{subpath:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_first_party_plugin(plugin_id: str, subpath: str, request: Request) -> Response:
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

    target_url = f"{upstream.rstrip('/')}/{subpath.lstrip('/')}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP
    }
    settings = state.config_store.load_settings()
    fwd_headers["X-Chassis-Plugin-Id"] = plugin_id
    fwd_headers["X-Chassis-Plugin-Token"] = loaded.token
    fwd_headers["X-Chassis-Theme"] = settings.ui_theme

    body = await request.body()
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=60.0, write=30.0, pool=5.0))
    req = client.build_request(
        method=request.method,
        url=target_url,
        headers=fwd_headers,
        content=body if body else None,
    )
    try:
        upstream_resp = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"Plugin upstream unreachable: {exc}") from exc

    resp_headers = {
        k: v
        for k, v in upstream_resp.headers.items()
        if k.lower() not in _HOP_BY_HOP and k.lower() != "content-length"
    }

    async def _iter_stream():
        try:
            async for chunk in upstream_resp.aiter_bytes():
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _iter_stream(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
    )
