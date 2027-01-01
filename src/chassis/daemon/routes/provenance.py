"""Immutable SHA-256 Provenance Snapshot endpoint (`GET /api/v1/provenance/{target_id}`)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from chassis.daemon.security import require_scope_dep
from chassis.ecosystem.provenance import resolve_provenance_snapshot

router = APIRouter(prefix="/api/v1/provenance", tags=["provenance"])


@router.get("/{target_id:path}", dependencies=[Depends(require_scope_dep("provenance:read"))])
async def get_provenance(target_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.chassis
    try:
        return await asyncio.to_thread(
            resolve_provenance_snapshot,
            target_id,
            workspace=state.workspace,
            config_store=state.config_store,
            artifact_registry=state.artifact_registry,
            template_registry=state.template_registry,
            lora_registry=state.lora_registry,
            registry=state.registry,
            hw=state.hardware,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
