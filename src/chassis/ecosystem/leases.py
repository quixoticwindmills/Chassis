"""Exclusive evaluation lease coordinator (`router_exclusive` & `ephemeral_worker`) with journal rollback."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx

from chassis.core.config_store import ConfigStore
from chassis.core.models import HardwareProfile, LeaseRecord, RunConfig, utc_now_iso
from chassis.core.proc import capture_process_identity
from chassis.core.recovery import AUTH_NOT_EXISTED_SENTINEL, RecoveryJournalManager
from chassis.core.secrets import SecretsStore, generate_api_key, hash_api_key
from chassis.core.workspace import Workspace
from chassis.db.repos.audit_repo import AuditRepository
from chassis.engines.registry import EngineRegistry
from chassis.hardware.nvml import NvmlSession
from chassis.hardware.power import PowerController
from chassis.hardware.probe import _safe_nvml_call
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.router.client import RouterClient
from chassis.worker.supervisor import (
    WorkerSpecFile,
    resolve_config_launch_assets,
    run_supervised_worker,
    spawn_ephemeral_worker,
)


class LeaseConflictError(RuntimeError):
    """Raised when a requested lease overlaps GPU/RAM pools held by an active lease."""


def _read_live_power_limit_w(nvml_backend: Any | None, gpu_uuid: str) -> int | None:
    """Query live NVML enforced power limit in watts for `gpu_uuid`, returning None if unavailable."""
    try:
        with NvmlSession(nvml_backend) as nvml:
            if nvml is None:
                return None
            handle = _safe_nvml_call(nvml.nvmlDeviceGetHandleByUUID, gpu_uuid)
            if handle is None:
                return None
            plim_mw = _safe_nvml_call(nvml.nvmlDeviceGetEnforcedPowerLimit, handle)
            if plim_mw is not None:
                return int(round(float(plim_mw) / 1000.0))
    except Exception:
        return None
    return None


def _router_config_uses_auth_file(workspace: Workspace) -> bool:
    """Return True if llama-swap.yaml currently configures `authFile` (or if llama-swap.yaml isn't written yet)."""
    cfg_path = workspace.llama_swap_yaml
    if not cfg_path.is_file():
        return workspace.auth_yaml.exists()
    try:
        import yaml

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for rule in data.get("auth") or []:
            if isinstance(rule, dict) and rule.get("use") == "authFile":
                return True
        return False
    except Exception:
        return workspace.auth_yaml.exists()


@dataclass
class ActiveLeaseState:
    record: LeaseRecord
    paused_configs: list[str] = field(default_factory=list)
    auth_backup_path: Path | None = None
    scoped_router_key: str | None = None
    endpoint_url: str | None = None
    worker_stop_event: asyncio.Event | None = None
    worker_task: asyncio.Task[Any] | None = None
    keepalive_task: asyncio.Task[None] | None = None
    power_baselines_w: dict[str, int] = field(default_factory=dict)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _config_pools(config: RunConfig) -> set[str]:
    pools = {g.pool for g in config.placement.gpus}
    if config.placement.offload_strategy != "vram_only" or "ram" in config.placement.calibrated_capacities_mib:
        pools.add("ram")
    return pools


async def _wait_healthy(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=1.5) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(url)).status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.05)
    return False


class LeaseManager:
    """Coordinates exclusive GPU/RAM evaluation leases with TTL expiry, heartbeat, and crash rollback."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        config_store: ConfigStore,
        secrets: SecretsStore,
        recovery: RecoveryJournalManager,
        audit_repo: AuditRepository,
        router_client: RouterClient,
        registry: EngineRegistry,
        artifact_registry: ArtifactRegistry,
        hw_provider: Any,
        power_controller: PowerController | None = None,
        nvml_backend: Any | None = None,
        reaper_interval_s: float = 1.0,
    ) -> None:
        self.workspace = workspace
        self.config_store = config_store
        self.secrets = secrets
        self.recovery = recovery
        self.audit_repo = audit_repo
        self.router_client = router_client
        self.registry = registry
        self.artifact_registry = artifact_registry
        self.hw_provider = hw_provider
        self.power_controller = power_controller
        self.nvml_backend = nvml_backend
        self.reaper_interval_s = reaper_interval_s

        self._leases: dict[str, ActiveLeaseState] = {}
        self._lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._reaper_task: asyncio.Task[None] | None = None
        if getattr(router_client, "admin_token_provider", None) is None:
            router_client.admin_token_provider = lambda: self.secrets.get_router_admin_token()

    def list_leases(self) -> list[dict[str, Any]]:
        return [
            {
                **st.record.model_dump(mode="json"),
                "endpoint_url": st.endpoint_url,
                "paused_configs": list(st.paused_configs),
            }
            for st in self._leases.values()
        ]

    def get_lease(self, lease_id: str) -> ActiveLeaseState | None:
        return self._leases.get(lease_id)

    def _find_conflicting_configs(self, target_pools: set[str], exclude_config_id: str | None = None) -> list[str]:
        conflicting: list[str] = []
        for config in self.config_store.list_configs():
            if not config.enabled or config.status == "disabled":
                continue
            if exclude_config_id and config.config_id == exclude_config_id:
                continue
            if _config_pools(config) & target_pools:
                conflicting.append(config.config_id)
        return sorted(conflicting)

    async def acquire(
        self,
        *,
        mode: Literal["router_exclusive", "ephemeral_worker"],
        owner: str,
        target_config_id: str,
        ttl_seconds: int = 300,
        restrict_router_auth: bool = False,
        power_limits_w: dict[str, int] | None = None,
        binary_path_override: Path | None = None,
        prefer_systemd: bool = False,
    ) -> dict[str, Any]:
        """Acquire an exclusive evaluation lease with full recovery_journal protection."""
        async with self._lock:
            config = self.config_store.load_config(target_config_id)
            if config is None:
                raise KeyError(f"Config {target_config_id!r} not found")

            target_pools = _config_pools(config)
            # Check for pool conflict against existing leases
            for existing in self._leases.values():
                if restrict_router_auth and existing.record.scoped_auth_active:
                    raise LeaseConflictError(
                        f"Router auth is already restricted by lease {existing.record.lease_id} ({existing.record.owner})"
                    )
                overlap = set(existing.record.target_pools) & target_pools
                if overlap:
                    raise LeaseConflictError(
                        f"Pools {sorted(overlap)} already leased by {existing.record.lease_id} ({existing.record.owner})"
                    )

            lease_id = f"lease-{uuid.uuid4().hex[:12]}"
            now = datetime.now(UTC)
            expires_at = (now + timedelta(seconds=max(5, int(ttl_seconds)))).isoformat().replace("+00:00", "Z")
            hw: HardwareProfile = self.hw_provider()

            state = ActiveLeaseState(
                record=LeaseRecord(
                    lease_id=lease_id,
                    mode=mode,
                    owner=owner,
                    target_config_id=target_config_id,
                    target_pools=sorted(target_pools),
                    created_at=utc_now_iso(),
                    expires_at=expires_at,
                    scoped_auth_active=False,
                )
            )

            try:
                # 1. Pause & unload conflicting configs (journaled BEFORE mutating router; fail loudly on pause error)
                exclude = target_config_id if mode == "router_exclusive" else None
                to_pause = self._find_conflicting_configs(target_pools, exclude_config_id=exclude)
                if to_pause:
                    self.recovery.record_paused_configs(to_pause)
                    paused_ok: list[str] = []
                    for sid in to_pause:
                        await self.router_client.pause_config(sid)
                        paused_ok.append(sid)
                        state.paused_configs = list(paused_ok)
                        with contextlib.suppress(Exception):
                            await self.router_client.unload_config(sid)

                # 2. Optional rig power cap lock (journaled with live pre-mutation baseline)
                if power_limits_w and self.power_controller is not None and self.power_controller.enabled:
                    validated = self.power_controller.validate_and_clamp(hw, power_limits_w)
                    for pci, watts in validated.items():
                        gpu = hw.gpu_by_pci(pci)
                        if gpu:
                            live_w = await asyncio.to_thread(
                                _read_live_power_limit_w, self.nvml_backend, gpu.gpu_uuid
                            )
                            base_w = (
                                live_w
                                if live_w is not None
                                else (int(gpu.power_default_w) if gpu.power_default_w else None)
                            )
                            if base_w is not None:
                                state.power_baselines_w[pci] = base_w
                                self.recovery.record_power_baseline(pci, base_w)
                        await self.power_controller.set_power_limit(
                            hw, pci, watts, record_recovery=True
                        )

                # 3. Mode-specific isolation setup
                lease_warnings: list[str] = []
                if mode == "router_exclusive":
                    state.endpoint_url = self.router_client.base_url
                    if config.scheduling.ttl_seconds > 0 and config.scheduling.ttl_seconds < ttl_seconds:
                        lease_warnings.append(
                            f"Config {target_config_id!r} has ttl_seconds={config.scheduling.ttl_seconds}s < lease ttl={ttl_seconds}s; "
                            "activate Eval Mode (disable_ttl_eviction=true) to guarantee no idle eviction during long grading pauses."
                        )
                    if restrict_router_auth:
                        if self.workspace.llama_swap_yaml.is_file() and not _router_config_uses_auth_file(self.workspace):
                            raise ValueError(
                                "Cannot enable restrict_router_auth: llama-swap.yaml was not compiled with authFile. "
                                "Configure config/auth.yaml and apply router config first."
                            )
                        # Ensure admin token is already in auth.yaml so the backup
                        # (and its restore) retains it; RouterClient prefers it.
                        self.secrets.ensure_router_admin_token()
                        if self.workspace.auth_yaml.exists():
                            self.secrets.write_auth_keys(self.secrets.load_auth_keys())
                        backup = self.secrets.backup_auth_yaml(f"auth.yaml.{lease_id}.bak")
                        if backup is not None:
                            self.recovery.record_auth_backup(backup, prior_existed=True)
                            state.auth_backup_path = backup
                        else:
                            self.recovery.record_auth_backup(
                                AUTH_NOT_EXISTED_SENTINEL, prior_existed=False
                            )
                        scoped_key = generate_api_key("chs_lease_")
                        keys_to_write = [hash_api_key(scoped_key)]
                        self.secrets.ensure_router_admin_token()
                        daemon_router_key = self.secrets.get_secret("CHASSIS_ROUTER_API_KEY")
                        if daemon_router_key:
                            keys_to_write.append(hash_api_key(daemon_router_key))
                        self.secrets.write_auth_keys(keys_to_write)
                        state.scoped_router_key = scoped_key
                        state.record.scoped_auth_active = True

                    # Keepalive loop polls router liveness during the lease
                    async def _keepalive() -> None:
                        while True:
                            await asyncio.sleep(30.0)
                            with contextlib.suppress(Exception):
                                await self.router_client.running_models()

                    state.keepalive_task = asyncio.create_task(_keepalive(), name=f"lease-ka-{lease_id}")

                else:
                    # `ephemeral_worker`: spawn private isolated worker on ephemeral loopback port
                    artifact = self.artifact_registry.get_artifact(config.artifact_id)
                    if artifact is None:
                        raise FileNotFoundError(f"Artifact {config.artifact_id!r} not found for config {target_config_id!r}")
                    adapter = self.registry.get(config.engine_component)
                    if binary_path_override is not None:
                        bin_path = binary_path_override
                    else:
                        lock = self.config_store.load_upstream_lock()
                        bin_path = self.workspace.resolve_component_binary(lock, config.engine_component)

                    port = _free_port()
                    template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
                        config,
                        artifact,
                        config_store=self.config_store,
                        template_registry=ChatTemplateRegistry(self.workspace),
                        lora_registry=LoraRegistry(self.workspace),
                    )
                    if mmproj_path is not None and not artifact.mmproj_path:
                        artifact = artifact.model_copy(update={"mmproj_path": str(mmproj_path)})
                    self.recovery.record_ephemeral_worker(lease_id, pid=0, port=int(port), gpu_uuids=[g.gpu_uuid for g in hw.gpus])
                    stop_ev = asyncio.Event()
                    pid_box: list[int] = []

                    def _on_worker_started(h: Any) -> None:
                        pid_box.append(h.pid)
                        state.record.worker_pid = h.pid
                        state.record.worker_start_time = capture_process_identity(h.pid).start_time
                        self.recovery.record_lease(state.record)
                        self.recovery.record_ephemeral_worker(lease_id, pid=h.pid, port=int(port), gpu_uuids=[g.gpu_uuid for g in hw.gpus])

                    if self.nvml_backend is None:
                        # Production path: spawn isolated `chassis _worker --spec-file` subprocess
                        spec = WorkerSpecFile(
                            config=config,
                            artifact=artifact,
                            binary_path=str(bin_path),
                            template_path=str(template_path) if template_path else None,
                            lora_paths={str(k): str(v) for k, v in lora_paths.items()},
                            prefer_systemd=prefer_systemd,
                        )

                        async def _run_subproc_worker() -> None:
                            async with spawn_ephemeral_worker(
                                spec,
                                port=port,
                                chassis_home=self.workspace.root,
                            ) as proc:
                                if proc.pid:
                                    pid_box.append(proc.pid)
                                    state.record.worker_pid = proc.pid
                                    state.record.worker_start_time = capture_process_identity(proc.pid).start_time
                                    self.recovery.record_lease(state.record)
                                    self.recovery.record_ephemeral_worker(
                                        lease_id,
                                        pid=proc.pid,
                                        port=int(port),
                                        gpu_uuids=[g.gpu_uuid for g in hw.gpus],
                                    )
                                stop_wait = asyncio.create_task(stop_ev.wait())
                                proc_wait = asyncio.create_task(proc.wait())
                                try:
                                    await asyncio.wait(
                                        {stop_wait, proc_wait},
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                finally:
                                    stop_wait.cancel()
                                    proc_wait.cancel()

                        worker_task = asyncio.create_task(
                            _run_subproc_worker(),
                            name=f"lease-worker-{lease_id}",
                        )
                    else:
                        worker_task = asyncio.create_task(
                            run_supervised_worker(
                                workspace=self.workspace,
                                config=config,
                                artifact=artifact,
                                adapter=adapter,
                                binary_path=bin_path,
                                port=port,
                                hw=hw,
                                template_path=template_path,
                                lora_paths=lora_paths,
                                prefer_systemd=prefer_systemd,
                                nvml_backend=self.nvml_backend,
                                external_stop_event=stop_ev,
                                on_started=_on_worker_started,
                            ),
                            name=f"lease-worker-{lease_id}",
                        )
                    state.worker_stop_event = stop_ev
                    state.worker_task = worker_task
                    state.endpoint_url = f"http://127.0.0.1:{port}"
                    state.record.worker_port = port
                    # Record lease BEFORE _wait_healthy so crashes during startup are cleanly recovered
                    self.recovery.record_lease(state.record)

                    startup_timeout = float(getattr(adapter, "startup_timeout_s", 30.0))
                    healthy = await _wait_healthy(
                        f"{state.endpoint_url}{adapter.check_endpoint}",
                        timeout_s=startup_timeout,
                    )
                    if not healthy:
                        raise RuntimeError(f"Ephemeral lease worker failed health check on port {port}")
                    if pid_box:
                        state.record.worker_pid = pid_box[0]

                self._leases[lease_id] = state
                self.recovery.record_lease(state.record)
                await self.audit_repo.record(
                    category="lease",
                    actor=owner,
                    action="lease_acquired",
                    target=lease_id,
                    details={
                        "mode": mode,
                        "config_id": target_config_id,
                        "pools": state.record.target_pools,
                        "paused_configs": state.paused_configs,
                        "scoped_auth": state.record.scoped_auth_active,
                    },
                )
            except Exception:
                await self._teardown_state(state, hw)
                raise

            return {
                **state.record.model_dump(mode="json"),
                "endpoint_url": state.endpoint_url,
                "paused_configs": list(state.paused_configs),
                "scoped_router_api_key": state.scoped_router_key,
                "warnings": lease_warnings,
            }

    async def renew(self, lease_id: str, *, extend_seconds: int = 300) -> dict[str, Any]:
        async with self._lock:
            state = self._leases.get(lease_id)
            if state is None:
                raise KeyError(f"Lease {lease_id!r} not found")
            new_exp = (datetime.now(UTC) + timedelta(seconds=max(5, int(extend_seconds)))).isoformat().replace("+00:00", "Z")
            state.record.expires_at = new_exp
            self.recovery.record_lease(state.record)
            return {
                **state.record.model_dump(mode="json"),
                "endpoint_url": state.endpoint_url,
            }

    async def _teardown_state(self, state: ActiveLeaseState, hw: HardwareProfile) -> None:
        if state.keepalive_task is not None:
            state.keepalive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await state.keepalive_task

        if state.worker_stop_event is not None:
            state.worker_stop_event.set()
        if state.worker_task is not None:
            try:
                await asyncio.wait_for(state.worker_task, timeout=20.0)
            except TimeoutError:
                state.worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await state.worker_task
            except Exception:
                pass

        # Resume paused configs BEFORE restoring auth.yaml: RouterClient prefers
        # CHASSIS_ROUTER_ADMIN_TOKEN, which is only valid in the lease-restricted
        # auth.yaml. Restoring first would make resume_config() fail 401 and leave
        # paused_configs dirty in the journal.
        if state.paused_configs:
            resumed_ok: list[str] = []
            for sid in state.paused_configs:
                try:
                    await self.router_client.resume_config(sid)
                    resumed_ok.append(sid)
                except Exception:
                    pass
            if resumed_ok:
                self.recovery.clear_paused_configs(resumed_ok)

        if state.auth_backup_path is not None:
            if self.secrets.restore_auth_yaml(state.auth_backup_path):
                self.recovery.clear_auth_backup()
        elif state.record.scoped_auth_active:
            # If there was no prior auth.yaml before lease, remove the temporary restriction
            self.workspace.auth_yaml.unlink(missing_ok=True)
            self.recovery.clear_auth_backup()

        if state.power_baselines_w and self.power_controller is not None and self.power_controller.enabled:
            for pci, watts in state.power_baselines_w.items():
                try:
                    await self.power_controller.set_power_limit(hw, pci, watts)
                    self.recovery.clear_power_baseline(pci)
                except Exception:
                    pass

        with contextlib.suppress(Exception):
            self.recovery.clear_ephemeral_worker(state.record.lease_id)
        self.recovery.clear_lease(state.record.lease_id)

    async def release(self, lease_id: str, *, reason: str = "released") -> bool:
        async with self._lock:
            state = self._leases.pop(lease_id, None)
            if state is None:
                return False
            hw: HardwareProfile = self.hw_provider()
            await self._teardown_state(state, hw)
            await self.audit_repo.record(
                category="lease",
                actor=state.record.owner,
                action=f"lease_{reason}",
                target=lease_id,
                details={"mode": state.record.mode, "config_id": state.record.target_config_id},
            )
            return True

    async def reap_expired(self) -> list[str]:
        now = datetime.now(UTC)
        expired_ids = [
            lid for lid, st in list(self._leases.items()) if _parse_iso(st.record.expires_at) <= now
        ]
        for lid in expired_ids:
            await self.release(lid, reason="expired")
        return expired_ids

    async def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            with contextlib.suppress(Exception):
                await self.reap_expired()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.reaper_interval_s)

    def start(self) -> None:
        self._stop_event.clear()
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._reaper_loop(), name="chassis-lease-reaper")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        for lid in list(self._leases):
            await self.release(lid, reason="shutdown")
