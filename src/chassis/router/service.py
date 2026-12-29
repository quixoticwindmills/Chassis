"""Canonical RouterService serializing llama-swap compilation, validation, promotion, and lifecycle."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chassis.bench.estimator import compute_calibrated_capacity_mib, estimate_memory_footprint
from chassis.core.config_store import ConfigStore
from chassis.core.models import HardwareProfile, ModelArtifact, RunConfig
from chassis.core.workspace import Workspace
from chassis.engines.registry import EngineRegistry
from chassis.router.client import RouterClient
from chassis.router.compiler import (
    ConfigValidator,
    RouterApplyResult,
    compile_llama_swap_config,
    make_llama_swap_validator,
    promote_staged_router_config,
    stage_and_promote_router_config,
)
from chassis.router.lifecycle import RouterLifecycleManager, RouterProcessInfo

logger = logging.getLogger(__name__)


class RouterService:
    """Single source of truth for compiling, validating, staging, and promoting llama-swap configs."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        config_store: ConfigStore,
        registry: EngineRegistry,
        router_client: RouterClient,
        router_lifecycle: RouterLifecycleManager,
        hw_provider: Callable[[], HardwareProfile],
        artifacts_provider: Callable[[], dict[str, ModelArtifact]],
        extra_models_provider: Callable[[], dict[str, dict[str, Any]] | None] | None = None,
        config_validator_override: ConfigValidator | None = None,
    ) -> None:
        self.workspace = workspace
        self.config_store = config_store
        self.registry = registry
        self.router_client = router_client
        self.router_lifecycle = router_lifecycle
        self.hw_provider = hw_provider
        self.artifacts_provider = artifacts_provider
        self.extra_models_provider = extra_models_provider
        self.config_validator_override = config_validator_override
        self._lock = asyncio.Lock()
        if getattr(router_client, "admin_token_provider", None) is None:
            try:
                from chassis.core.secrets import SecretsStore

                _secrets = SecretsStore(workspace)
                router_client.admin_token_provider = lambda: _secrets.get_router_admin_token()
            except Exception:
                pass

    def resolve_validator(self, override: ConfigValidator | None = None) -> ConfigValidator:
        if override is not None:
            return override
        if self.config_validator_override is not None:
            return self.config_validator_override
        lock = self.config_store.load_upstream_lock()
        binary = self.workspace.resolve_component_binary(lock, "llama-swap")
        return make_llama_swap_validator(binary)

    def _compute_fallback_estimates(
        self,
        configs: list[RunConfig],
        hw: HardwareProfile,
        artifacts_by_id: dict[str, ModelArtifact],
    ) -> dict[str, dict[str, int]]:
        estimates: dict[str, dict[str, int]] = {}
        uuid_vram = {g.gpu_uuid: g.vram_usable_mib for g in hw.gpus}
        pci_vram = {g.pci_bus_id: g.vram_usable_mib for g in hw.gpus}
        pool_vram = {g.pool: g.vram_usable_mib for g in hw.gpus}
        target_ram_mib = hw.host_memory.ram_usable_mib or hw.host_memory.ram_total_mib or 32768

        for config in configs:
            if not config.enabled or config.status in ("disabled", "ready"):
                continue
            art = artifacts_by_id.get(config.artifact_id)
            if art is None:
                continue
            try:
                exclusive_gpu_pool = False
                try:
                    manifest = self.registry.get_manifest(config.engine_component)
                    exclusive_gpu_pool = bool(manifest.serving.exclusive_gpu_pool_default)
                except KeyError:
                    pass

                config_vram = 0
                for pg in config.placement.gpus:
                    config_vram += (
                        uuid_vram.get(pg.gpu_uuid, 0)
                        or pci_vram.get(pg.pci_bus_id, 0)
                        or pool_vram.get(pg.pool, 0)
                    )
                if config.placement.gpus:
                    target_vram_mib = config_vram or sum(g.vram_usable_mib for g in hw.gpus) or 24576
                else:
                    target_vram_mib = 0

                raw_moe = config.runtime.engine_config_overrides.get("moe_ram_mib")
                moe_ram_mib = (
                    int(raw_moe)
                    if isinstance(raw_moe, (int, float)) and raw_moe > 0
                    else None
                )

                est = estimate_memory_footprint(
                    artifact=art,
                    n_ctx=config.runtime.n_ctx,
                    parallel=config.runtime.parallel,
                    kv_quant=config.runtime.kv_quant,
                    offload_strategy=config.placement.offload_strategy,
                    target_vram_mib=target_vram_mib,
                    target_ram_mib=target_ram_mib,
                    moe_ram_mib=moe_ram_mib,
                    engine_component=config.engine_component,
                    registry=self.registry,
                )
                caps: dict[str, int] = {}
                if config.placement.gpus and est.estimated_vram_mib > 0:
                    per_gpu = max(1, int(est.estimated_vram_mib / len(config.placement.gpus)))
                    for g in config.placement.gpus:
                        ceiling = pool_vram.get(g.pool) or uuid_vram.get(g.gpu_uuid) or per_gpu
                        if exclusive_gpu_pool and ceiling > 0:
                            caps[g.pool] = ceiling
                        else:
                            budget = compute_calibrated_capacity_mib(
                                per_gpu,
                                max(ceiling, 1),
                                margin_pct=config.placement.calibration_margin_pct,
                            )
                            caps[g.pool] = budget.calibrated_mib
                if est.estimated_ram_mib > 0 and (
                    config.placement.offload_strategy != "vram_only" or not config.placement.gpus
                ):
                    ram_budget = compute_calibrated_capacity_mib(
                        int(est.estimated_ram_mib),
                        max(target_ram_mib, 1),
                        margin_pct=config.placement.calibration_margin_pct,
                    )
                    caps["ram"] = ram_budget.calibrated_mib
                if caps:
                    estimates[config.config_id] = caps
            except Exception:
                logger.warning(
                    "Failed to compute fallback memory estimate for config %s",
                    config.config_id,
                    exc_info=True,
                )
                continue
        return estimates

    async def compile_and_apply(
        self,
        *,
        extra_models: dict[str, dict[str, Any]] | None = None,
        force: bool = False,
        config_validator: ConfigValidator | None = None,
        hw_override: HardwareProfile | None = None,
    ) -> RouterApplyResult:
        """Compile canonical llama-swap.yaml, validate in a worker thread, and stage/promote."""
        async with self._lock:
            settings = self.config_store.load_settings()
            configs = self.config_store.list_configs()
            roles = self.config_store.load_roles()
            hw = hw_override or self.hw_provider()
            artifacts_by_id = self.artifacts_provider()
            merged_extra = extra_models
            if merged_extra is None and self.extra_models_provider is not None:
                merged_extra = self.extra_models_provider() or None
            fallback_estimates = self._compute_fallback_estimates(configs, hw, artifacts_by_id)

            compiled = compile_llama_swap_config(
                workspace=self.workspace,
                hw=hw,
                configs=configs,
                roles=roles,
                settings=settings,
                registry=self.registry,
                artifacts_by_id=artifacts_by_id,
                fallback_estimates=fallback_estimates or None,
                extra_models=merged_extra,
            )
            validator = self.resolve_validator(config_validator)
            in_flight = self.router_client.state.in_flight_requests
            return await asyncio.to_thread(
                stage_and_promote_router_config,
                workspace=self.workspace,
                compiled=compiled,
                validator=validator,
                in_flight_requests=in_flight,
                force=force,
            )

    async def promote_pending_if_idle(
        self,
        *,
        config_validator: ConfigValidator | None = None,
    ) -> bool:
        """Promote `llama-swap.pending.yaml` under the service lock if present and router is idle."""
        async with self._lock:
            if not self.workspace.llama_swap_pending_yaml.exists():
                return False
            if self.router_client.state.in_flight_requests > 0:
                return False
            validator = self.resolve_validator(config_validator)
            return await asyncio.to_thread(
                promote_staged_router_config,
                workspace=self.workspace,
                validator=validator,
            )

    def ensure_running(
        self,
        binary_path: Path | None = None,
        config_path: Path | None = None,
    ) -> RouterProcessInfo | None:
        """Attach to or launch the decoupled sibling llama-swap process if binary & config exist."""
        bin_path = binary_path
        if bin_path is None:
            lock = self.config_store.load_upstream_lock()
            try:
                bin_path = self.workspace.resolve_component_binary(lock, "llama-swap")
            except Exception:
                return None
        cfg_path = config_path or self.workspace.llama_swap_yaml
        if not bin_path.is_file() or not cfg_path.is_file():
            return None
        return self.router_lifecycle.ensure_running(bin_path, cfg_path)
