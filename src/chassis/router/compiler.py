"""Deterministic compiler from configs.d/*.yaml + roles.yaml -> validated llama-swap.yaml."""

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
    RunConfig,
    SettingsConfig,
)
from chassis.core.workspace import Workspace
from chassis.engines.registry import EngineRegistry, build_registry


class RouterCompileError(ValueError):
    """Raised when config/role definitions violate router compiler invariants."""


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
    configs: list[RunConfig],
    roles: RolesConfig,
    extra_models: dict[str, dict[str, Any]] | None = None,
    *,
    compilable_ids: set[str] | None = None,
) -> None:
    """Enforce strict global uniqueness across enabled config_id \u222a role.id \u222a extra_models,
    and verify every role with a non-null config_id targets an enabled compilable config.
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

    for config in configs:
        if not config.enabled or config.status == "disabled":
            continue
        _claim(config.config_id, f"config:{config.config_id}")
        if compilable_ids is None or config.config_id in compilable_ids:
            valid_targets.add(config.config_id)

    if extra_models:
        for model_id in extra_models:
            _claim(model_id, f"plugin_model:{model_id}")
            valid_targets.add(model_id)

    dangling: list[str] = []
    for role in roles.roles:
        existing = owners.get(role.id)
        if existing is not None and not existing.startswith("role:"):
            collisions.append(f"{role.id!r} claimed by both {existing} and role:{role.id}")
        else:
            owners[role.id] = f"role:{role.id}"
        if role.config_id is not None and role.config_id not in valid_targets:
            dangling.append(f"role {role.id!r} -> unknown target {role.config_id!r}")

    if collisions:
        raise RouterCompileError(
            "Global identifier collision across config_id / role.id / plugin models: "
            + "; ".join(collisions)
        )
    if dangling:
        raise RouterCompileError("Dangling role target(s): " + "; ".join(dangling))


def _compute_capacity_pools(hw: HardwareProfile) -> dict[str, int]:
    pools: dict[str, int] = {}
    for gpu in hw.gpus:
        pools[gpu.pool] = max(0, int(gpu.vram_usable_mib))
    pools["ram"] = max(0, int(hw.host_memory.ram_usable_mib))
    return pools


def _resolve_config_capacities(
    config: RunConfig,
    pools: dict[str, int],
    *,
    fallback_estimates: dict[str, dict[str, int]] | None = None,
    warnings: list[str],
    exclusive_gpu_pool: bool = False,
) -> dict[str, int]:
    """Return integer MiB capacity map for a config, never emitting empty `{}`."""

    def _apply_exclusive_gpu_lock(caps: dict[str, int]) -> dict[str, int]:
        if not exclusive_gpu_pool:
            return caps
        locked = dict(caps)
        for binding in config.placement.gpus:
            if binding.pool in pools and pools[binding.pool] > 0:
                locked[binding.pool] = pools[binding.pool]
        return locked

    if config.status == "ready" and config.placement.calibrated_capacities_mib:
        resolved: dict[str, int] = {}
        for pool_name, mib in config.placement.calibrated_capacities_mib.items():
            if pool_name != "ram" and pool_name not in pools:
                warnings.append(
                    f"Config {config.config_id!r} references removed/unknown GPU pool {pool_name!r}; stripping from capacities."
                )
                continue
            val = max(1, int(mib))
            if pool_name in pools and pools[pool_name] > 0:
                val = min(val, pools[pool_name])
            resolved[pool_name] = val
        if resolved:
            return _apply_exclusive_gpu_lock(resolved)

    if fallback_estimates and config.config_id in fallback_estimates:
        est = fallback_estimates[config.config_id]
        clamped: dict[str, int] = {}
        for pool_name, mib in est.items():
            ceiling = pools.get(pool_name)
            val = max(1, int(mib))
            if ceiling is not None and ceiling > 0:
                val = min(val, ceiling)
            clamped[pool_name] = val
        if clamped:
            warnings.append(
                f"Config {config.config_id!r} ({config.status}) using conservative analytical fallback capacities."
            )
            return _apply_exclusive_gpu_lock(clamped)

    lock_caps: dict[str, int] = {}
    for binding in config.placement.gpus:
        if binding.pool not in pools:
            warnings.append(
                f"Config {config.config_id!r} binds removed/unknown GPU pool {binding.pool!r}."
            )
            continue
        ceiling = pools.get(binding.pool)
        if ceiling is not None and ceiling > 0:
            lock_caps[binding.pool] = ceiling
        else:
            lock_caps[binding.pool] = 1
    if config.placement.offload_strategy != "vram_only" and "ram" not in lock_caps:
        lock_caps["ram"] = max(1, pools.get("ram", 4096))
    if not lock_caps:
        lock_caps["ram"] = max(1, pools.get("ram", 4096))
    warnings.append(
        f"Config {config.config_id!r} ({config.status}) using exclusive pool-ceiling fallback capacities."
    )
    return lock_caps


def compile_llama_swap_config(
    *,
    workspace: Workspace,
    hw: HardwareProfile,
    configs: list[RunConfig],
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
    """Compile Chassis configs and API roles into llama-swap YAML."""
    effective_settings = settings or SettingsConfig()
    reg = registry or build_registry(workspace)
    os_kind = target_os or os.name
    warnings: list[str] = []
    cmd_prefix = _resolve_chassis_cmd_prefix(chassis_executable)

    compilable_configs: list[tuple[RunConfig, Any]] = []
    for config in sorted(configs, key=lambda c: c.config_id):
        if not config.enabled or config.status == "disabled":
            continue
        try:
            adapter = reg.get(config.engine_component)
        except KeyError:
            warnings.append(
                f"Config {config.config_id!r} references unknown engine {config.engine_component!r}; "
                "skipping config during router compilation."
            )
            continue
        compilable_configs.append((config, adapter))

    _validate_global_identifier_uniqueness(
        configs,
        roles,
        extra_models=extra_models,
        compilable_ids={c.config_id for c, _ in compilable_configs},
    )
    pools = _compute_capacity_pools(hw)

    models_section: dict[str, dict[str, Any]] = {}
    preload_configs: list[str] = []
    max_startup_timeout_s = 120

    for config, adapter in compilable_configs:
        adapter_timeout = int(getattr(adapter, "startup_timeout_s", 120) or 120)
        max_startup_timeout_s = max(max_startup_timeout_s, adapter_timeout)
        worker_nonce = (worker_nonces or {}).get(config.config_id) or uuid.uuid4().hex[:8]
        cmd_parts = [
            *cmd_prefix,
            "_worker",
            "--config",
            config.config_id,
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
            "ttl": int(config.scheduling.ttl_seconds),
            "unloadTimeout": 25,
            "evict_cost": int(config.scheduling.evict_cost),
            "capacities": _resolve_config_capacities(
                config,
                pools,
                fallback_estimates=fallback_estimates,
                warnings=warnings,
                exclusive_gpu_pool=exclusive_gpu_pool,
            ),
        }
        if not config.expose_in_api:
            model_entry["unlisted"] = True
        if config.display_name:
            model_entry["name"] = config.display_name

        if os_kind == "nt":
            stop_parts = [
                *cmd_prefix,
                "_worker-stop",
                "--config",
                config.config_id,
                "--port",
                "${PORT}",
                "--chassis-home",
                str(workspace.root),
                "--nonce",
                worker_nonce,
            ]
            model_entry["cmdStop"] = _quote_cmd(stop_parts, target_os=os_kind)

        if artifacts_by_id and config.artifact_id in artifacts_by_id:
            upstream_name = adapter.upstream_model_name(config, artifacts_by_id[config.artifact_id])
            if upstream_name:
                model_entry["useModelName"] = upstream_name
        if getattr(adapter, "lora_routing_mode", "none") == "model_name":
            model_entry.setdefault("useModelName", config.config_id)

        raw_sampler_non_null = {
            k: v for k, v in config.sampler.model_dump(mode="json").items() if v is not None
        }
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

        filters: dict[str, Any] = {}
        if inject_sampler_via_router:
            filters["setParams"] = dict(sampler_non_null)
        dedup_strip = list(dict.fromkeys(p.strip() for p in config.runtime.strip_params if p.strip()))
        if dedup_strip:
            filters["stripParams"] = ", ".join(dedup_strip)
        if filters:
            model_entry["filters"] = filters

        models_section[config.config_id] = model_entry
        if config.scheduling.preload:
            preload_configs.append(config.config_id)

    if extra_models:
        for model_id, model_cfg in extra_models.items():
            if model_id in models_section:
                raise RouterCompileError(f"Plugin model ID {model_id!r} collides with existing config")
            models_section[model_id] = dict(model_cfg)

    compiled_config: dict[str, Any] = {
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

    if auth_enabled is not None:
        use_auth = auth_enabled
    elif effective_settings.router_auth_enabled is not None:
        use_auth = bool(effective_settings.router_auth_enabled) and workspace.auth_yaml.exists()
    else:
        use_auth = workspace.auth_yaml.exists()
    if use_auth:
        compiled_config["auth"] = [
            {
                "use": "authFile",
                "settings": {
                    "path": str(workspace.auth_yaml.resolve()),
                },
            }
        ]

    pinned = {r.id: r.config_id for r in roles.roles if r.config_id}
    if pinned:
        compiled_config["profiles"] = {"default": {"pins": pinned}}

    on_startup: dict[str, Any] = {}
    if preload_configs:
        on_startup["preload"] = preload_configs
    if pinned:
        on_startup["profile"] = "default"
    if on_startup:
        compiled_config["hooks"] = {"on_startup": on_startup}

    compiled_config["models"] = models_section

    yaml_text = yaml.safe_dump(compiled_config, sort_keys=False, allow_unicode=True)
    return CompiledRouterConfig(config=compiled_config, yaml_text=yaml_text, warnings=warnings)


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

    if not force and active.is_file():
        try:
            if active.read_text(encoding="utf-8") == compiled.yaml_text:
                pending.unlink(missing_ok=True)
                return RouterApplyResult(
                    status="applied",
                    pending_path=pending,
                    active_path=active,
                    validated=True,
                    warnings=list(compiled.warnings),
                    reason="No changes; active router config already up to date",
                )
        except OSError:
            pass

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
