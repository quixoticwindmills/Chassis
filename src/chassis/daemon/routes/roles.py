"""RoleAlias & Named Rig Operating Modes routes (`config/roles.yaml` + live profile switching)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from chassis.core.models import RolesConfig
from chassis.daemon.security import require_scope_dep

router = APIRouter(prefix="/api/v1", tags=["roles"])


@router.get("/roles", dependencies=[Depends(require_scope_dep("roles:read"))])
async def get_roles(request: Request) -> dict:
    state = request.app.state.chassis
    return state.config_store.load_roles().model_dump(mode="json")


@router.put("/roles", dependencies=[Depends(require_scope_dep("roles:write"))])
async def update_roles(roles: RolesConfig, request: Request) -> dict:
    state = request.app.state.chassis
    state.config_store.save_roles(roles)
    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="roles_updated",
        details={"active_mode": roles.active_mode, "modes": list(roles.modes)},
    )
    return roles.model_dump(mode="json")


@router.post(
    "/modes/{mode_id}/activate",
    dependencies=[Depends(require_scope_dep("roles:write"))],
)
async def activate_mode(mode_id: str, request: Request) -> dict:
    state = request.app.state.chassis
    roles = state.config_store.load_roles()
    if mode_id not in roles.modes:
        raise HTTPException(status_code=404, detail=f"Rig operating mode {mode_id!r} not found")

    prev_mode = roles.modes.get(roles.active_mode)
    new_mode = roles.modes[mode_id]
    ttl_policy_changed = (
        bool(prev_mode.disable_ttl_eviction) if prev_mode else False
    ) != bool(new_mode.disable_ttl_eviction)

    roles.active_mode = mode_id
    state.config_store.save_roles(roles)

    live_switched = False
    recompiled = False
    router_error: str | None = None

    # Apply Rig Mode's configured power profile (if any) without dirtying recovery_journal
    power_profile_applied: str | None = None
    if new_mode.power_profile:
        settings = state.config_store.load_settings()
        prof = next(
            (p for p in settings.power_profiles if p.id == new_mode.power_profile),
            None,
        )
        if prof is not None:
            if prof.limits_w and settings.power_enabled and state.power_controller.enabled:
                try:
                    await state.power_controller.apply_power_limits(
                        state.hardware,
                        prof.limits_w,
                        psu_cap_w=settings.power_psu_cap_w,
                        record_recovery=False,
                    )
                except Exception as exc:
                    router_error = str(exc)
            settings.active_power_profile = prof.id
            state.config_store.save_settings(settings)
            power_profile_applied = prof.id

    # When `disable_ttl_eviction` changes (e.g., entering/leaving Eval Mode), recompile llama-swap.yaml
    # so per-model `ttl: 0` takes effect; otherwise use zero-reload `PUT /api/profiles/active`.
    if ttl_policy_changed:
        try:
            await state.apply_router_config()
            recompiled = True
        except Exception as exc:
            router_error = str(exc)

    try:
        await state.router_client.set_active_profile(mode_id)
        live_switched = True
    except Exception as exc:
        router_error = router_error or str(exc)

    await state.audit_repo.record(
        category="router",
        actor=request.scope.get("chassis_auth_actor", "user"),
        action="mode_activated",
        target=mode_id,
        details={
            "live_switched": live_switched,
            "recompiled": recompiled,
            "router_error": router_error,
        },
    )
    return {
        "active_mode": mode_id,
        "live_switched": live_switched,
        "recompiled": recompiled,
        "router_error": router_error,
        "power_profile_applied": power_profile_applied,
    }
