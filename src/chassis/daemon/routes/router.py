"""Router compilation, validation, staged reload, pause/resume, and status routes."""

from __future__ import annotations

from typing import Any
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from chassis.daemon.security import require_admin
from chassis.router.compiler import RouterCompileError, RouterValidationError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/router",
    tags=["router"],
    dependencies=[Depends(require_admin)],
)


class RouterApplyRequest(BaseModel):
    force: bool = False


class RouterPauseRequest(BaseModel):
    config_id: str | None = None


@router.get("/status")
async def get_router_status(request: Request) -> dict:
    state = request.app.state.chassis
    proc_info = state.router_lifecycle.status()
    if proc_info.running and not state.router_client.state.model_states:
        try:
            async with state.router_client._make_client(timeout=2.0) as client:
                resp = await client.get("/running")
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("running") or []:
                    if isinstance(item, dict) and item.get("model") and item.get("state"):
                        state.router_client.state.model_states[str(item["model"])] = str(item["state"])
        except Exception:
            pass
    return {
        "process": {
            "running": proc_info.running,
            "pid": proc_info.pid,
            "mode": proc_info.mode,
            "listen_addr": proc_info.listen_addr,
            "config_path": proc_info.config_path,
        },
        "live": state.router_client.state.to_dict(),
        "pending_staged": state.workspace.llama_swap_pending_yaml.exists(),
    }


@router.post("/apply")
async def apply_router_config(body: RouterApplyRequest, request: Request) -> dict:
    state = request.app.state.chassis
    try:
        result = await state.apply_router_config(force=body.force)
    except RouterCompileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RouterValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action=f"router_config_{result.status}",
        details={
            "validated": result.validated,
            "warnings": result.warnings,
            "reason": result.reason,
        },
    )
    return {
        "status": result.status,
        "validated": result.validated,
        "warnings": result.warnings,
        "reason": result.reason,
        "pending_staged": state.workspace.llama_swap_pending_yaml.exists(),
    }


@router.post("/pause")
async def pause_router(body: RouterPauseRequest, request: Request) -> dict:
    state = request.app.state.chassis
    if body.config_id:
        state.recovery.record_paused_configs([body.config_id])
        await state.router_client.pause_config(body.config_id)
        return {"paused": [body.config_id]}
    state.recovery.record_paused_configs(["*"])
    await state.router_client.pause_all()
    return {"paused": ["*"]}


class RouterChatTestRequest(BaseModel):
    model: str
    prompt: str = "Reply with a single word: ok"
    max_tokens: int = 32
    temperature: float | None = None


@router.post("/chat-test")
async def router_chat_test(body: RouterChatTestRequest, request: Request) -> dict[str, Any]:
    """Daemon-authenticated Quick Test proxy so LAN browsers never connect directly to router_host:router_port."""
    state = request.app.state.chassis
    payload: dict[str, Any] = {
        "model": body.model,
        "messages": [{"role": "user", "content": body.prompt}],
        "max_tokens": max(1, min(int(body.max_tokens), 512)),
        "stream": False,
    }
    if body.temperature is not None:
        payload["temperature"] = body.temperature
    try:
        async with state.router_client._make_client(timeout=60.0) as client:
            resp = await client.post("/v1/chat/completions", json=payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Router unreachable: {exc}") from exc
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
    return resp.json()


async def apply_config_power(state: Any, config_id: str) -> None:
    try:
        config = state.config_store.load_config(config_id)
    except Exception:
        return
    if config is None:
        return
    try:
        settings = state.config_store.load_settings()
    except Exception:
        return
    if not settings.power_enabled or not state.power_controller.enabled:
        return
    try:
        limits: dict[str, int] | None = None
        if config.power_limits_w:
            limits = dict(config.power_limits_w)
        elif config.power_profile:
            profile = next(
                (p for p in settings.power_profiles if p.id == config.power_profile), None
            )
            if profile is not None and profile.limits_w:
                limits = dict(profile.limits_w)
        if limits:
            await state.power_controller.apply_power_limits(
                state.hardware,
                limits,
                psu_cap_w=settings.power_psu_cap_w,
                record_recovery=False,
            )
    except Exception:
        logger.warning("Failed to apply power limits for config %s", config_id, exc_info=True)


async def _warm_config(state: Any, config_id: str) -> dict[str, Any]:
    import asyncio

    await apply_config_power(state, config_id)
    payload = {
        "model": config_id,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }
    # If global inference is paused, unpause before warming the requested config
    if state.router_client.state.paused_all:
        try:
            await state.router_client.resume_all()
            state.recovery.clear_paused_configs()
        except Exception:
            pass

    # Retry briefly if llama-swap is mid-reload (poll interval is ~2s) or was globally paused
    delays = (1.5, 2.5)
    last_exc: Exception | None = None
    resp = None
    for attempt in range(len(delays) + 1):
        try:
            async with state.router_client._make_client(timeout=180.0) as client:
                resp = await client.post("/v1/chat/completions", json=payload)
            if resp.status_code < 400:
                return {"config_id": config_id, "warmed": True, "status_code": resp.status_code}
            if resp.status_code == 503 and "all inference is paused" in resp.text.lower() and attempt < len(delays):
                try:
                    await state.router_client.resume_all()
                    state.recovery.clear_paused_configs()
                except Exception:
                    pass
                await asyncio.sleep(0.4)
                continue
            if resp.status_code not in {404, 500, 502, 503} or attempt >= len(delays):
                raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
        except HTTPException:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= len(delays):
                raise HTTPException(status_code=502, detail=f"Router unreachable: {exc}") from exc
        await asyncio.sleep(delays[attempt])
    raise HTTPException(status_code=502, detail=f"Router warm failed: {last_exc}")


@router.post("/configs/{config_id}/warm")
async def router_warm_config(config_id: str, request: Request) -> dict[str, Any]:
    """Daemon-authenticated warm-launch proxy that triggers model load via local llama-swap."""
    return await _warm_config(request.app.state.chassis, config_id)


@router.post("/roles/{role_id}/warm")
async def router_warm_role(role_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    role = state.config_store.load_roles().get(role_id)
    if role is None:
        raise HTTPException(status_code=404, detail=f"Role {role_id!r} not found")
    if role.config_id is None:
        raise HTTPException(status_code=409, detail=f"Role {role_id!r} has no config pinned")
    result = await _warm_config(state, role.config_id)
    return {"role_id": role_id, "config_id": role.config_id, "warmed": True, "status_code": result.get("status_code")}


@router.post("/resume")
async def resume_router(body: RouterPauseRequest, request: Request) -> dict:
    state = request.app.state.chassis
    if body.config_id:
        if state.router_client.state.paused_all:
            await state.router_client.resume_all()
            state.recovery.clear_paused_configs()
        await state.router_client.resume_config(body.config_id)
        state.recovery.clear_paused_configs([body.config_id])
        return {"resumed": [body.config_id]}
    await state.router_client.resume_all()
    state.recovery.clear_paused_configs()
    return {"resumed": ["*"]}
