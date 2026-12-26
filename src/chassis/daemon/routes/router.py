"""Router compilation, validation, staged reload, pause/resume, and status routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from chassis.daemon.security import require_admin
from chassis.router.compiler import RouterCompileError, RouterValidationError

router = APIRouter(
    prefix="/api/v1/router",
    tags=["router"],
    dependencies=[Depends(require_admin)],
)


class RouterApplyRequest(BaseModel):
    force: bool = False


class RouterPauseRequest(BaseModel):
    slot_id: str | None = None


@router.get("/status")
async def get_router_status(request: Request) -> dict:
    state = request.app.state.chassis
    proc_info = state.router_lifecycle.status()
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
    if body.slot_id:
        state.recovery.record_paused_slots([body.slot_id])
        await state.router_client.pause_slot(body.slot_id)
        return {"paused": [body.slot_id]}
    state.recovery.record_paused_slots(["*"])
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


@router.post("/slots/{slot_id}/warm")
async def router_warm_slot(slot_id: str, request: Request) -> dict[str, Any]:
    """Daemon-authenticated warm-launch proxy that triggers model load via local llama-swap."""
    state = request.app.state.chassis
    payload = {
        "model": slot_id,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }
    try:
        async with state.router_client._make_client(timeout=180.0) as client:
            resp = await client.post("/v1/chat/completions", json=payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Router unreachable: {exc}") from exc
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
    return {"slot_id": slot_id, "warmed": True, "status_code": resp.status_code}


@router.post("/resume")
async def resume_router(body: RouterPauseRequest, request: Request) -> dict:
    state = request.app.state.chassis
    if body.slot_id:
        await state.router_client.resume_slot(body.slot_id)
        state.recovery.clear_paused_slots([body.slot_id])
        return {"resumed": [body.slot_id]}
    await state.router_client.resume_all()
    state.recovery.clear_paused_slots()
    return {"resumed": ["*"]}
