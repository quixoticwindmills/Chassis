"""Deterministic compiler from slots.d/*.yaml + roles.yaml -> validated llama-swap.yaml."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from chassis.core.config_store import atomic_write_text
from chassis.core.models import (
    HardwareProfile,
    ModelArtifact,
    RolesConfig,
    SettingsConfig,
    SlotConfig,
)
from chassis.core.workspace import Workspace
from chassis.engines.registry import EngineRegistry, build_registry


class RouterCompileError(ValueError):
    """Raised when slot/alias/role definitions violate router compiler invariants."""


class RouterValidationError(RuntimeError):
    """Raised when `llama-swap -config <pending> -validate` rejects a compiled config."""


@dataclass
class CompiledRouterConfig:
    config: dict[str, Any]
    yaml_text: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class RouterApplyResult:
    status: str  # "applied" | "staged"
    pending_path: Path
    active_path: Path
    validated: bool
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None


ConfigValidator = Callable[[Path], tuple[bool, str]]


def _quote_cmd(parts: list[str], *, target_os: str) -> str:
    if target_os == "nt":
        quoted: list[str] = []
        for p in parts:
            if any(ch in p for ch in (" ", "\t", '"')):
                quoted.append('"' + p.replace('"', '\\"') + '"')
            else:
                quoted.append(p)
        return " ".join(quoted)
    return " ".join(shlex.quote(p) for p in parts)


def _resolve_chassis_cmd_prefix(chassis_executable: str | None) -> list[str]:
    """Resolve an absolute `chassis` command prefix bound to the active Python environment."""
    if chassis_executable is not None:
        return [chassis_executable]
    exe_name = "chassis.exe" if os.name == "nt" else "chassis"
    sibling = Path(sys.executable).resolve().parent / exe_name
    if sibling.is_file() and (os.name == "nt" or os.access(sibling, os.X_OK)):
        return [str(sibling)]
    return [sys.executable, "-m", "chassis.cli.main"]


def _validate_global_identifier_uniqueness(
    slots: list[SlotConfig],
    roles: RolesConfig,
    extra_models: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Enforce strict global uniqueness across slot_id ∪ alias_id ∪ role_id ∪ extra_models,
    and verify every RoleAlias target resolves to an enabled slot, alias, or plugin model.
    """
    owners: dict[str, str] = {}
    collisions: list[str] = []
    valid_targets: set[str] = set()

    def _claim(identifier: str, owner: str) -> None:
        existing = owners.get(identifier)
        if existing is not None and existing != owner:
            collisions.append(f"{identifier!r} claimed by both {existing} and {owner}")
        else:
            owners[identifier] = owner

    for slot in slots:
        if not slot.enabled or slot.status == "disabled":
            continue
        _claim(slot.slot_id, f"slot:{slot.slot_id}")
        valid_targets.add(slot.slot_id)
        for va in slot.virtual_aliases:
            _claim(va.alias_id, f"alias:{slot.slot_id}:{va.alias_id}")
            valid_targets.add(va.alias_id)

    if extra_models:
        for model_id in extra_models:
            _claim(model_id, f"plugin_model:{model_id}")
            valid_targets.add(model_id)

    dangling: list[str] = []
    for mode_id, mode in roles.modes.items():
        for role_id, target_id in mode.roles.items():
            existing = owners.get(role_id)
            if existing is not None and not existing.startswith("role:"):
                collisions.append(
                    f"{role_id!r} claimed by both {existing} and role:{mode_id}.{role_id}"
                )
            else:
                owners[role_id] = f"role:{role_id}"
            if target_id not in valid_targets:
                dangling.append(f"mode {mode_id!r} role {role_id!r} -> unknown target {target_id!r}")

    if collisions:
        raise RouterCompileError(
            "Global identifier collision across slot_id / alias_id / role_id / plugin models: "
            + "; ".join(collisions)
        )
    if dangling:
        raise RouterCompileError(
            "Dangling RoleAlias target(s): " + "; ".join(dangling)
        )


def _compute_capacity_pools(hw: HardwareProfile) -> dict[str, int]:
    pools: dict[str, int] = {}
    for gpu in hw.gpus:
        pools[gpu.pool] = max(0, int(gpu.vram_usable_mib))
    pools["ram"] = max(0, int(hw.host_memory.ram_usable_mib))
    return pools


def _resolve_slot_capacities(
    slot: SlotConfig,
    pools: dict[str, int],
    *,
    fallback_estimates: dict[str, dict[str, int]] | None = None,
    warnings: list[str],
    exclusive_gpu_pool: bool = False,
) -> dict[str, int]:
    """Return integer MiB capacity map for a slot, never emitting empty `{}`."""

    def _apply_exclusive_gpu_lock(caps: dict[str, int]) -> dict[str, int]:
        if not exclusive_gpu_pool:
            return caps
        locked = dict(caps)
        for binding in slot.placement.gpus:
            if binding.pool in pools and pools[binding.pool] > 0:
                locked[binding.pool] = pools[binding.pool]
        return locked

    if slot.status == "ready" and slot.placement.calibrated_capacities_mib:
        resolved: dict[str, int] = {}
        for pool_name, mib in slot.placement.calibrated_capacities_mib.items():
            if pool_name != "ram" and pool_name not in pools:
                warnings.append(
                    f"Slot {slot.slot_id!r} references removed/unknown GPU pool {pool_name!r}; stripping from capacities."
                )
                continue
            val = max(1, int(mib))
            if pool_name in pools and pools[pool_name] > 0:
                val = min(val, pools[pool_name])
            resolved[pool_name] = val
        if resolved:
            return _apply_exclusive_gpu_lock(resolved)

    # Uncalibrated or needs_recalibration: NEVER emit {}!
    # 1. Try conservative analytical estimate + margin clamped to pool ceiling
    if fallback_estimates and slot.slot_id in fallback_estimates:
        est = fallback_estimates[slot.slot_id]
        clamped: dict[str, int] = {}
        for pool_name, mib in est.items():
            ceiling = pools.get(pool_name)
            val = max(1, int(mib))
            if ceiling is not None and ceiling > 0:
                val = min(val, ceiling)
            clamped[pool_name] = val
        if clamped:
            warnings.append(
                f"Slot {slot.slot_id!r} ({slot.status}) using conservative analytical fallback capacities."
            )
            return _apply_exclusive_gpu_lock(clamped)

    # 2. Exclusive safety lock: claim full target GPU pool ceiling(s)
    lock_caps: dict[str, int] = {}
    for binding in slot.placement.gpus:
        if binding.pool not in pools:
            warnings.append(
                f"Slot {slot.slot_id!r} binds removed/unknown GPU pool {binding.pool!r}."
            )
            continue
        ceiling = pools.get(binding.pool)
        if ceiling is not None and ceiling > 0:
            lock_caps[binding.pool] = ceiling
        else:
            # Unknown pool ceiling — emit conservative non-zero lock
            lock_caps[binding.pool] = 1
    if slot.placement.offload_strategy != "vram_only" and "ram" not in lock_caps:
        lock_caps["ram"] = max(1, pools.get("ram", 4096))
    if not lock_caps:
        lock_caps["ram"] = max(1, pools.get("ram", 4096))
    warnings.append(
        f"Slot {slot.slot_id!r} ({slot.status}) using exclusive pool-ceiling fallback capacities."
    )
    return lock_caps


def _filter_api_exposed_roles(roles: RolesConfig, settings: SettingsConfig) -> RolesConfig:
    """Exclude UI-only organization categories (`api_exposed=False`) from llama-swap profiles."""
    hidden_role_ids = {r.id for r in settings.role_definitions if not r.api_exposed}
    if not hidden_role_ids or not roles.modes:
        return roles
    filtered_modes = {
        mode_id: mode.model_copy(
            update={
                "roles": {
                    role_id: target_id
                    for role_id, target_id in mode.roles.items()
                    if role_id not in hidden_role_ids
                }
            }
        )
        for mode_id, mode in roles.modes.items()
    }
    return roles.model_copy(update={"modes": filtered_modes})


def compile_llama_swap_config(
    *,
    workspace: Workspace,
    hw: HardwareProfile,
    slots: list[SlotConfig],
    roles: RolesConfig,
    settings: SettingsConfig | None = None,
    registry: EngineRegistry | None = None,
    artifacts_by_id: dict[str, ModelArtifact] | None = None,
    fallback_estimates: dict[str, dict[str, int]] | None = None,
    extra_models: dict[str, dict[str, Any]] | None = None,
    chassis_executable: str | None = None,
    target_os: str | None = None,
    auth_enabled: bool | None = None,
    worker_nonces: dict[str, str] | None = None,
) -> CompiledRouterConfig:
    """Compile Chassis slots, VirtualAliases, and RoleAlias modes into llama-swap YAML."""
    effective_settings = settings or SettingsConfig()
    effective_roles = _filter_api_exposed_roles(roles, effective_settings)
    reg = registry or build_registry(workspace)
    os_kind = target_os or os.name
    warnings: list[str] = []
    cmd_prefix = _resolve_chassis_cmd_prefix(chassis_executable)

    # Filter out slots referencing unknown/uninstalled engines BEFORE validating unique role assignments
    compilable_slots: list[tuple[SlotConfig, Any]] = []
    for slot in sorted(slots, key=lambda s: s.slot_id):
        if not slot.enabled or slot.status == "disabled":
            continue
        try:
            adapter = reg.get(slot.engine_component)
        except KeyError:
            warnings.append(
                f"Slot {slot.slot_id!r} references unknown engine {slot.engine_component!r}; "
                "skipping slot during router compilation."
            )
            continue
        compilable_slots.append((slot, adapter))

    _validate_global_identifier_uniqueness(
        [s for s, _ in compilable_slots],
        effective_roles,
        extra_models=extra_models,
    )
    pools = _compute_capacity_pools(hw)

    active_mode = effective_roles.modes.get(effective_roles.active_mode)
    disable_ttl = bool(active_mode.disable_ttl_eviction) if active_mode else False

    models_section: dict[str, dict[str, Any]] = {}
    preload_slots: list[str] = []
    max_startup_timeout_s = 120

    for slot, adapter in compilable_slots:
        adapter_timeout = int(getattr(adapter, "startup_timeout_s", 120) or 120)
        max_startup_timeout_s = max(max_startup_timeout_s, adapter_timeout)
        worker_nonce = (worker_nonces or {}).get(slot.slot_id) or uuid.uuid4().hex[:8]
        cmd_parts = [
            *cmd_prefix,
            "_worker",
            "--slot",
            slot.slot_id,
            "--port",
            "${PORT}",
            "--chassis-home",
            str(workspace.root),
        ]
        if os_kind == "nt":
            cmd_parts.extend(["--nonce", worker_nonce])
        manifest = getattr(adapter, "manifest", None)
        exclusive_gpu_pool = bool(
            getattr(getattr(manifest, "serving", None), "exclusive_gpu_pool_default", False)
        )
        model_entry: dict[str, Any] = {
            "cmd": _quote_cmd(cmd_parts, target_os=os_kind),
            "proxy": "http://127.0.0.1:${PORT}",
            "checkEndpoint": adapter.check_endpoint,
            "ttl": 0 if disable_ttl else int(slot.scheduling.ttl_seconds),
            "unloadTimeout": 25,
            "evict_cost": int(slot.scheduling.evict_cost),
            "capacities": _resolve_slot_capacities(
                slot,
                pools,
                fallback_estimates=fallback_estimates,
                warnings=warnings,
                exclusive_gpu_pool=exclusive_gpu_pool,
            ),
        }
        if slot.display_name:
            model_entry["name"] = slot.display_name

        if os_kind == "nt":
            stop_parts = [
                *cmd_prefix,
                "_worker-stop",
                "--slot",
                slot.slot_id,
                "--port",
                "${PORT}",
                "--chassis-home",
                str(workspace.root),
                "--nonce",
                worker_nonce,
            ]
            model_entry["cmdStop"] = _quote_cmd(stop_parts, target_os=os_kind)

        if artifacts_by_id and slot.artifact_id in artifacts_by_id:
            upstream_name = adapter.upstream_model_name(slot, artifacts_by_id[slot.artifact_id])
            if upstream_name:
                model_entry["useModelName"] = upstream_name

        # VirtualAlias compilation:
        # - Parameterized entries compile EXCLUSIVELY into filters.setParamsByID (never duplicated in aliases:)
        # - Parameterless entries compile into aliases:
        # - Slot-level `strip_params` compiles to filters.stripParams; alias-level strip_params are NOT
        #   hoisted onto the base slot (which would strip params from sibling aliases).
        plain_aliases: list[str] = []
        set_params_by_id: dict[str, dict[str, Any]] = {}
        slot_strip_params: list[str] = list(slot.runtime.strip_params)

        lora_routing_mode = getattr(adapter, "lora_routing_mode", "none")
        loaded_lora_by_id = {lr.id: lr.lora_id for lr in slot.runtime.loaded_loras}
        loaded_lora_names = {lr.lora_id for lr in slot.runtime.loaded_loras}

        # For engines like vLLM that apply sampler defaults per-request rather than via CLI flags
        raw_sampler_non_null = {
            k: v for k, v in slot.sampler.model_dump(mode="json").items() if v is not None
        }
        # OpenAI / vLLM per-request JSON uses `repetition_penalty` rather than `repeat_penalty`
        sampler_non_null: dict[str, Any] = {}
        for k, v in raw_sampler_non_null.items():
            target_key = "repetition_penalty" if k == "repeat_penalty" else k
            sampler_non_null[target_key] = v
        inject_sampler_via_router = (
            manifest is not None
            and not manifest.launch.sampler_flags
            and manifest.launch.config_file is None
            and bool(sampler_non_null)
        )

        has_lora_model_override = False
        for va in slot.virtual_aliases:
            if va.strip_params:
                warnings.append(
                    f"VirtualAlias {va.alias_id!r} specifies strip_params={va.strip_params}, "
                    "but llama-swap filters.stripParams is slot-scoped; set strip_params on slot.runtime instead."
                )
            if va.is_parameterized:
                params = dict(va.set_params)
                if "repeat_penalty" in params and inject_sampler_via_router and "repetition_penalty" not in params:
                    params["repetition_penalty"] = params.pop("repeat_penalty")
                # Translate model_name-routed LoRA aliases (e.g. vLLM --lora-modules) to `model: <lora_id>`
                if lora_routing_mode == "model_name":
                    if "lora_id" in params:
                        params["model"] = str(params.pop("lora_id"))
                        has_lora_model_override = True
                    elif isinstance(params.get("lora"), list) and params["lora"]:
                        first = params["lora"][0]
                        if isinstance(first, dict) and first.get("id") in loaded_lora_by_id:
                            params.pop("lora")
                            params["model"] = loaded_lora_by_id[first["id"]]
                            has_lora_model_override = True
                    elif isinstance(params.get("lora"), str) and params["lora"] in loaded_lora_names:
                        params["model"] = str(params.pop("lora"))
                        has_lora_model_override = True
                if inject_sampler_via_router:
                    params = {**sampler_non_null, **params}
                set_params_by_id[va.alias_id] = params
            else:
                if inject_sampler_via_router:
                    set_params_by_id[va.alias_id] = dict(sampler_non_null)
                else:
                    plain_aliases.append(va.alias_id)

        # For `model_name`-routed engines (e.g., vLLM `--served-model-name <slot_id>`):
        # - When no LoRA VirtualAlias overrides `model`, emit `useModelName: <slot_id>` so RoleAliases
        #   and VirtualAliases never send unknown model IDs to vLLM.
        # - When a LoRA VirtualAlias DOES override `model`, omit top-level `useModelName` (which would
        #   clobber per-alias `model: <lora_id>`) and ensure non-LoRA aliases route to `slot.slot_id`.
        if lora_routing_mode == "model_name":
            if not has_lora_model_override:
                model_entry.setdefault("useModelName", slot.slot_id)
            else:
                for va_params in set_params_by_id.values():
                    va_params.setdefault("model", slot.slot_id)

        if plain_aliases:
            model_entry["aliases"] = list(dict.fromkeys(plain_aliases))

        filters: dict[str, Any] = {}
        if inject_sampler_via_router:
            filters["setParams"] = dict(sampler_non_null)
        if set_params_by_id:
            filters["setParamsByID"] = set_params_by_id
        dedup_strip = list(dict.fromkeys(p.strip() for p in slot_strip_params if p.strip()))
        if dedup_strip:
            filters["stripParams"] = ", ".join(dedup_strip)
        if filters:
            model_entry["filters"] = filters

        models_section[slot.slot_id] = model_entry
        if slot.scheduling.preload:
            preload_slots.append(slot.slot_id)

    # Merge any extra plugin-registered models (e.g., ComfyUI sharing GPU pools)
    if extra_models:
        for model_id, model_cfg in extra_models.items():
            if model_id in models_section:
                raise RouterCompileError(f"Plugin model ID {model_id!r} collides with existing slot")
            models_section[model_id] = dict(model_cfg)

    config: dict[str, Any] = {
        "healthCheckTimeout": max(120, max_startup_timeout_s),
        "includeAliasesInList": True,
        "routing": {
            "router": {
                "use": "capacity",
                "settings": {
                    "capacity": {
                        "pools": pools,
                    },
                },
            }
        },
    }

    use_auth = workspace.auth_yaml.exists() if auth_enabled is None else auth_enabled
    if use_auth:
        config["auth"] = [
            {
                "use": "authFile",
                "settings": {
                    "path": str(workspace.auth_yaml.resolve()),
                },
            }
        ]

    if effective_roles.modes:
        profiles_section: dict[str, Any] = {}
        for mode_id, mode in effective_roles.modes.items():
            profiles_section[mode_id] = {
                "pins": dict(mode.roles),
            }
        config["profiles"] = profiles_section

    on_startup: dict[str, Any] = {}
    if preload_slots:
        on_startup["preload"] = preload_slots
    if effective_roles.active_mode and effective_roles.active_mode in effective_roles.modes:
        on_startup["profile"] = effective_roles.active_mode
    if on_startup:
        config["hooks"] = {"on_startup": on_startup}

    config["models"] = models_section

    yaml_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    return CompiledRouterConfig(config=config, yaml_text=yaml_text, warnings=warnings)


def make_llama_swap_validator(llama_swap_bin: Path) -> ConfigValidator:
    """Create the mandatory pre-flight `llama-swap -config <path> -validate` validator."""

    def _validate(config_path: Path) -> tuple[bool, str]:
        if not llama_swap_bin.is_file():
            return False, f"llama-swap binary not found at {llama_swap_bin}"
        try:
            proc = subprocess.run(
                [str(llama_swap_bin), "-config", str(config_path), "-validate"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            output = (proc.stdout + "\n" + proc.stderr).strip()
            return proc.returncode == 0, output
        except Exception as exc:
            return False, str(exc)

    return _validate


def stage_and_promote_router_config(
    *,
    workspace: Workspace,
    compiled: CompiledRouterConfig,
    validator: ConfigValidator,
    in_flight_requests: int = 0,
    force: bool = False,
) -> RouterApplyResult:
    """Write `llama-swap.pending.yaml`, run `-validate` gate, and promote atomically when idle."""
    pending = workspace.llama_swap_pending_yaml
    active = workspace.llama_swap_yaml

    atomic_write_text(pending, compiled.yaml_text)

    ok, message = validator(pending)
    if not ok:
        pending.unlink(missing_ok=True)
        raise RouterValidationError(f"llama-swap -validate failed: {message}")

    if in_flight_requests > 0 and not force:
        return RouterApplyResult(
            status="staged",
            pending_path=pending,
            active_path=active,
            validated=True,
            warnings=list(compiled.warnings),
            reason=f"Deferred promotion while {in_flight_requests} request(s) are in flight",
        )

    atomic_write_text(active, compiled.yaml_text)
    pending.unlink(missing_ok=True)
    return RouterApplyResult(
        status="applied",
        pending_path=pending,
        active_path=active,
        validated=True,
        warnings=list(compiled.warnings),
    )


def promote_staged_router_config(
    *,
    workspace: Workspace,
    validator: ConfigValidator | None = None,
) -> bool:
    """Promote an already-staged `llama-swap.pending.yaml` once traffic becomes idle."""
    pending = workspace.llama_swap_pending_yaml
    if not pending.exists():
        return False
    if validator is not None:
        ok, message = validator(pending)
        if not ok:
            pending.unlink(missing_ok=True)
            raise RouterValidationError(f"Staged config validation failed: {message}")
    content = pending.read_text(encoding="utf-8")
    atomic_write_text(workspace.llama_swap_yaml, content)
    pending.unlink(missing_ok=True)
    return True
