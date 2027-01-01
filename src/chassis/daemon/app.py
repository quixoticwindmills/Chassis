"""FastAPI control-plane app factory, lifespan orchestration, and WS broadcast hub."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chassis import __version__
from chassis.bench.runner import BenchmarkRunner
from chassis.core.config_store import ConfigStore
from chassis.core.migration import migrate_workspace_v2
from chassis.core.models import EphemeralWorkerRecord, HardwareProfile, LeaseRecord, SettingsConfig
from chassis.core.network import format_http_url
from chassis.core.proc import read_process_cmdline, terminate_process
from chassis.core.recovery import (
    AUTH_NOT_EXISTED_SENTINEL,
    RecoveryJournalManager,
    RecoveryReport,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.daemon import services as daemon_services
from chassis.daemon.routes import bench as bench_routes
from chassis.daemon.routes import configs as configs_routes
from chassis.daemon.routes import engines as engines_routes
from chassis.daemon.routes import hardware as hardware_routes
from chassis.daemon.routes import leases as leases_routes
from chassis.daemon.routes import library as library_routes
from chassis.daemon.routes import plugins as plugins_routes
from chassis.daemon.routes import provenance as provenance_routes
from chassis.daemon.routes import roles as roles_routes
from chassis.daemon.routes import router as router_routes
from chassis.daemon.routes import system as system_routes
from chassis.daemon.routes import updates as updates_routes
from chassis.daemon.routes import ws as ws_routes
from chassis.daemon.security import ControlPlaneSecurityMiddleware, allow_authenticated
from chassis.daemon.services import EngineInstallJobRegistry
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.db.repos.telemetry_repo import TelemetryRepository
from chassis.ecosystem.leases import LeaseManager
from chassis.ecosystem.plugins import PluginManager
from chassis.engines.registry import EngineRegistry, build_registry
from chassis.hardware.drift import HardwareDriftReport, reconcile_hardware_drift
from chassis.hardware.power import (
    LinuxSudoersPowerController,
    NoopPowerController,
    PowerController,
    bundled_priv_helper_sha256,
    resolve_default_helper_path,
)
from chassis.hardware.probe import probe_hardware
from chassis.hardware.telemetry import TelemetryCollector, TelemetrySnapshot
from chassis.library.artifacts import ArtifactRegistry, infer_family_name, slugify_family_name
from chassis.library.egress_watchdog import EgressWatchdog
from chassis.library.hf_downloader import DownloadJob, DownloadJobManager, HuggingFaceClient
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.router.client import RouterClient, RouterEvent
from chassis.router.compiler import (
    ConfigValidator,
    RouterApplyResult,
)
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.router.service import RouterService
from chassis.updates.manager import UpdateManager

logger = logging.getLogger(__name__)


def _terminate_orphaned_pid(
    pid: int,
    *,
    expected_start_time: float | None = None,
) -> bool:
    """Terminate an orphaned ephemeral_worker PID, verifying identity first."""
    if pid <= 0 or pid == os.getpid():
        return False
    if expected_start_time is None:
        cmdline = read_process_cmdline(pid)
        if cmdline and not any(
            tok in " ".join(cmdline).lower()
            for tok in ("_worker", "chassis", "llama", "basalt", "strata", "ninfer", "vllm", "tabby", "python")
        ):
            return False
    if os.name == "posix":
        proc_dir = Path(f"/proc/{pid}")
        if proc_dir.exists():
            try:
                if proc_dir.stat().st_uid != os.getuid():
                    return False
            except OSError:
                return False
    return terminate_process(pid, expected_start_time=expected_start_time, grace_s=3.0)


class StreamHub:
    """Broadcasts multiplexed 1 Hz telemetry and router SSE events to WebSocket subscribers."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    def register(self, ws: WebSocket) -> None:
        self._clients.add(ws)

    def unregister(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


class DaemonState:
    """Shared runtime container attached to `app.state.chassis`."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        nvml_backend: Any | None = None,
        router_base_url: str | None = None,
        config_validator: ConfigValidator | None = None,
        registry: EngineRegistry | None = None,
        power_controller: PowerController | None = None,
    ) -> None:
        self.workspace = workspace
        self.config_store = ConfigStore(workspace)
        self.secrets = SecretsStore(workspace)
        self.secrets.ensure_router_admin_token()
        self.secrets.ensure_admin_token()
        self.recovery = RecoveryJournalManager(workspace)
        self.db = Database(workspace.db_path)
        self.telemetry_repo = TelemetryRepository(self.db)
        self.benchmark_repo = BenchmarkRepository(self.db)
        self.audit_repo = AuditRepository(self.db)
        settings = self.config_store.load_settings()
        self.registry = registry or build_registry(
            workspace, allow_python_hooks=settings.allow_engine_python_hooks
        )
        self.nvml_backend = nvml_backend
        self.engine_install_jobs = EngineInstallJobRegistry()
        self.stream_hub = StreamHub()
        self._config_validator_override = config_validator
        self._prev_router_model_states: dict[str, str] = {}
        self._pending_boot_pause_replay: bool = False

        self.router_lifecycle = RouterLifecycleManager(workspace, settings)
        base_url = router_base_url or format_http_url(settings.router_host, settings.router_port)
        self.router_client = RouterClient(
            base_url=base_url,
            api_key_provider=lambda: self.secrets.get_secret("CHASSIS_ROUTER_API_KEY"),
            admin_token_provider=lambda: self.secrets.get_router_admin_token(),
        )

        self.hardware: HardwareProfile = probe_hardware(settings, nvml_backend=nvml_backend)
        self.boot_drift_report: HardwareDriftReport | None = None
        self.boot_recovery_report: RecoveryReport | None = None
        self.extra_router_models: dict[str, dict[str, Any]] = {}
        self.plugin_tokens: dict[str, set[str]] = {}
        self.background_tasks: set[Any] = set()
        self.plugin_http_client = httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0),
        )

        # Power controller (opt-in Linux sudoers helper; zero-sudo Noop default)
        if power_controller is not None:
            self.power_controller: PowerController = power_controller
        elif settings.power_enabled and resolve_default_helper_path().is_file():
            self.power_controller = LinuxSudoersPowerController(
                expected_sha256=bundled_priv_helper_sha256(),
                recovery_journal=self.recovery,
                settings=settings,
            )
        else:
            self.power_controller = NoopPowerController()

        # Library registries & EgressWatchdog
        self.artifact_registry = ArtifactRegistry(
            workspace, self.config_store, engine_registry=self.registry
        )
        self.template_registry = ChatTemplateRegistry(workspace)
        self.lora_registry = LoraRegistry(workspace)
        self.egress_watchdog = EgressWatchdog(
            allowlist=settings.egress_allowlist,
            audit_repo=self.audit_repo,
        )
        self.hf_client = HuggingFaceClient(
            workspace,
            self.secrets,
            on_progress=self.stream_hub.broadcast,
        )
        self.download_manager = DownloadJobManager(
            self.hf_client,
            on_progress=self.stream_hub.broadcast,
            on_complete=self._on_download_complete,
        )
        self.benchmark_runner = BenchmarkRunner(
            workspace=workspace,
            db=self.db,
            config_store=self.config_store,
            recovery=self.recovery,
            router_client=self.router_client,
            power_controller=self.power_controller,
            nvml_backend=nvml_backend,
            registry=self.registry,
        )
        self.router_service = RouterService(
            workspace=workspace,
            config_store=self.config_store,
            registry=self.registry,
            router_client=self.router_client,
            router_lifecycle=self.router_lifecycle,
            hw_provider=lambda: self.hardware,
            artifacts_provider=lambda: {
                a.artifact_id: a for a in self.artifact_registry.list_artifacts()
            },
            extra_models_provider=lambda: self.extra_router_models or None,
            config_validator_override=config_validator,
        )
        self.update_manager = UpdateManager(
            workspace=workspace,
            config_store=self.config_store,
            db=self.db,
            recovery=self.recovery,
            registry=self.registry,
            router_client=self.router_client,
            router_lifecycle=self.router_lifecycle,
            router_service=self.router_service,
            nvml_backend=nvml_backend,
        )
        self.plugin_manager = PluginManager(workspace, self.plugin_tokens)
        self.lease_manager = LeaseManager(
            workspace=workspace,
            config_store=self.config_store,
            secrets=self.secrets,
            recovery=self.recovery,
            audit_repo=self.audit_repo,
            router_client=self.router_client,
            registry=self.registry,
            artifact_registry=self.artifact_registry,
            hw_provider=lambda: self.hardware,
            power_controller=self.power_controller,
            nvml_backend=nvml_backend,
        )
        self.benchmark_runner.lease_manager = self.lease_manager
        self.update_manager.lease_manager = self.lease_manager

        self.telemetry = TelemetryCollector(
            self.db,
            settings,
            nvml_backend=nvml_backend,
            config_store=self.config_store,
            active_config_ids_provider=self._running_config_ids,
            on_tick=self._on_telemetry_tick,
        )

    @property
    def _engine_install_jobs(self) -> dict[str, Any]:  # type: ignore[override]
        return self.engine_install_jobs.jobs

    @_engine_install_jobs.setter
    def _engine_install_jobs(self, value: dict[str, Any]) -> None:
        self.engine_install_jobs._jobs = dict(value)

    @property
    def _engine_install_tasks(self) -> dict[str, Any]:  # type: ignore[override]
        return self.engine_install_jobs.tasks

    @_engine_install_tasks.setter
    def _engine_install_tasks(self, value: dict[str, Any]) -> None:
        self.engine_install_jobs._tasks = dict(value)

    async def _on_download_complete(self, job: DownloadJob) -> None:
        from chassis.core.models import ModelFamilyRecord

        artifacts = await asyncio.to_thread(self.artifact_registry.scan)
        if not job.dest_dir:
            return
        dest_root = Path(job.dest_dir).resolve()
        matched = [
            art
            for art in artifacts
            if Path(art.path).resolve() == dest_root
            or dest_root in Path(art.path).resolve().parents
        ]
        if not matched:
            return
        saved = self.config_store.load_model_families()
        for art in matched:
            fam_id = job.family_slug or slugify_family_name(infer_family_name(art))
            target = next((f for f in saved.families if f.family_id == fam_id), None)
            if target is None:
                fam_name = job.family_slug or infer_family_name(art)
                target = ModelFamilyRecord(
                    family_id=fam_id,
                    name=fam_name,
                    origin=f"{job.repo_id} (Hugging Face)",
                    hf_repo=job.repo_id,
                    arch=art.arch,
                    artifact_ids=[art.artifact_id],
                )
                saved.families.append(target)
            elif art.artifact_id not in target.artifact_ids:
                target.artifact_ids.append(art.artifact_id)
        self.config_store.save_model_families(saved)

    def apply_settings_change(
        self, old_settings: SettingsConfig, new_settings: SettingsConfig
    ) -> None:
        """Hot-reload live daemon subsystems when settings.json is updated."""
        self.egress_watchdog.allowlist = list(new_settings.egress_allowlist)
        self.telemetry.settings = new_settings
        if (
            old_settings.power_enabled != new_settings.power_enabled
            or old_settings.power_psu_cap_w != new_settings.power_psu_cap_w
        ):
            if new_settings.power_enabled and resolve_default_helper_path().is_file():
                self.power_controller = LinuxSudoersPowerController(
                    expected_sha256=bundled_priv_helper_sha256(),
                    recovery_journal=self.recovery,
                    settings=new_settings,
                )
            else:
                self.power_controller = NoopPowerController()
            self.benchmark_runner.power_controller = self.power_controller
            self.lease_manager.power_controller = self.power_controller
        if old_settings.allow_engine_python_hooks != new_settings.allow_engine_python_hooks:
            self.registry.reload(allow_python_hooks=new_settings.allow_engine_python_hooks)
            self.artifact_registry.refresh_detectors(self.registry)

    def invalidate_configs_cache(self) -> None:
        if hasattr(self.telemetry, "invalidate_configs_cache"):
            self.telemetry.invalidate_configs_cache()

    async def apply_router_best_effort(self) -> None:
        with contextlib.suppress(Exception):
            await self.apply_router_config(force=False)

    def _running_config_ids(self) -> set[str]:
        return {
            config_id
            for config_id, st in self.router_client.state.model_states.items()
            if st.lower() in {"ready", "running", "starting"}
        }

    def _resolve_validator(self) -> ConfigValidator:
        return self.router_service.resolve_validator()

    async def _on_telemetry_tick(self, snapshot: TelemetrySnapshot) -> None:
        await self.stream_hub.broadcast(
            {
                "type": "telemetry",
                "host": asdict(snapshot.host),
                "gpus": [asdict(g) for g in snapshot.gpus],
                "vram_drift_alerts": [asdict(a) for a in snapshot.vram_drift_alerts],
            }
        )

    async def _on_router_event(self, event: RouterEvent) -> None:
        # One-shot deferred boot pause replay: only when startup left dirty
        # paused_configs (llama-swap wasn't listening yet). Manual pauses
        # recorded after startup must not be unpaused by SSE events.
        if self._pending_boot_pause_replay and not self.lease_manager.list_leases():
            try:
                await self.recovery.replay(router_resumer=self._resume_journal_configs)
            except Exception:
                logger.warning("Deferred boot pause replay failed", exc_info=True)
            else:
                if not self.recovery.load().paused_configs:
                    self._pending_boot_pause_replay = False
        if event.event_type in ("ProcessStateChange", "modelStatus"):

            pairs: list[tuple[str, str]] = []
            data = event.data if isinstance(event.data, dict) else {}
            inner = data.get("data")
            if isinstance(inner, list):
                for item in inner:
                    if isinstance(item, dict) and item.get("id") and item.get("state"):
                        pairs.append((str(item["id"]), str(item["state"])))
            elif isinstance(data.get("data"), dict):
                pass  # handled by single-model extraction below
            if not pairs and isinstance(inner, dict) and (inner.get("model") or inner.get("id")):
                pairs.append((str(inner.get("model") or inner.get("id")), str(inner.get("state") or inner.get("status"))))
            if not pairs:
                model_id = data.get("model") or data.get("id")
                state = data.get("state") or data.get("status")
                if model_id is not None and state is not None:
                    pairs.append((str(model_id), str(state)))
            for config_id, new_state in pairs:
                prev_state = self._prev_router_model_states.get(config_id)
                self._prev_router_model_states[config_id] = new_state
                if new_state in {"starting", "ready"} and prev_state != new_state and prev_state != "starting":
                    with contextlib.suppress(Exception):
                        await daemon_services.apply_config_power(self, config_id)
        await self.stream_hub.broadcast(
            {
                "type": "router_event",
                "event": event.event_type,
                "data": event.data,
                "live": self.router_client.state.to_dict(),
            }
        )

    async def _resume_journal_configs(self, configs: list[str]) -> None:
        if "*" in configs:
            await self.router_client.resume_all()
        else:
            for config_id in configs:
                await self.router_client.resume_config(config_id)

    def lookup_plugin_token(self, presented_token: str) -> tuple[str, set[str]] | set[str] | None:
        """Constant-time plugin Bearer token lookup returning `(actor, scopes)` via hmac.compare_digest."""
        token_to_id = {
            loaded.token: loaded.manifest.id for loaded in self.plugin_manager.list_plugins()
        }
        matched: tuple[str, set[str]] | None = None
        for registered_token, scopes in list(self.plugin_tokens.items()):
            if hmac.compare_digest(presented_token, registered_token):
                pid = token_to_id.get(registered_token)
                actor = f"plugin:{pid}" if pid else "plugin"
                matched = (actor, scopes)
        return matched

    async def _on_router_idle(self) -> None:
        if not self.workspace.llama_swap_pending_yaml.exists():
            return
        try:
            promoted = await self.router_service.promote_pending_if_idle()
            if promoted:
                await self.audit_repo.record(
                    category="router",
                    actor="daemon",
                    action="staged_config_auto_promoted",
                )
                await self.stream_hub.broadcast({"type": "router_promoted", "pending_staged": False})
        except Exception as exc:
            logger.exception("Failed to auto-promote staged llama-swap.pending.yaml")
            await self.audit_repo.record(
                category="router",
                actor="daemon",
                action="staged_config_promote_failed",
                details={"error": str(exc)},
            )

    async def apply_router_config(self, *, force: bool = False) -> RouterApplyResult:
        return await self.router_service.compile_and_apply(force=force)

    async def startup(
        self,
        *,
        start_telemetry: bool = True,
        start_router_sse: bool = True,
    ) -> None:
        self.workspace.ensure_layout()
        migrate_workspace_v2(self.workspace)
        await self.db.open()
        await self.db.migrate()

        # 1. Reconcile hardware drift vs saved hardware.json
        settings = self.config_store.load_settings()
        self.hardware = probe_hardware(settings, nvml_backend=self.nvml_backend)
        self.boot_drift_report = reconcile_hardware_drift(self.config_store, self.hardware)
        if self.boot_drift_report.drifted:
            await self.audit_repo.record(
                category="drift",
                actor="daemon",
                action="boot_hardware_drift",
                details={"affected_configs": self.boot_drift_report.affected_configs},
            )

        # 2. Ensure sibling llama-swap is up (if configured) before replaying paused-config recovery
        if start_router_sse and settings.auto_start_router:
            try:
                proc_info = await asyncio.to_thread(self.router_service.ensure_running)
                if proc_info is not None and proc_info.running and self.recovery.load().paused_configs:
                    # Wait briefly for newly started llama-swap to bind its HTTP socket before replaying
                    for _ in range(30):
                        if await self.router_client.health():
                            break
                        await asyncio.sleep(0.1)
            except Exception:
                logger.warning("Auto-start of sibling llama-swap failed", exc_info=True)

        # 3. Replay recovery_journal.json idempotently BEFORE serving API traffic
        async def _restore_auth(backup_path: Path) -> None:
            if str(backup_path) == AUTH_NOT_EXISTED_SENTINEL:
                self.workspace.auth_yaml.unlink(missing_ok=True)
            else:
                self.secrets.restore_auth_yaml(backup_path)

        async def _restore_power(pci_bus_id: str, watts: int) -> None:
            if not self.power_controller.enabled:
                raise RuntimeError(
                    f"Power controller disabled; cannot restore baseline {watts}W on {pci_bus_id}"
                )
            await self.power_controller.set_power_limit(self.hardware, pci_bus_id, watts)

        async def _clean_orphaned_lease(lease: LeaseRecord) -> None:
            killed = False
            if lease.worker_pid:
                killed = _terminate_orphaned_pid(
                    lease.worker_pid,
                    expected_start_time=lease.worker_start_time,
                )
            await self.audit_repo.record(
                category="lease",
                actor="daemon",
                action="orphaned_lease_replayed",
                target=lease.lease_id,
                details={"worker_pid": lease.worker_pid, "terminated": killed},
            )

        async def _clean_ephemeral_worker(rec: EphemeralWorkerRecord) -> None:
            if rec.pid:
                _terminate_orphaned_pid(rec.pid)
                from chassis.worker.nvml_barrier import wait_for_nvml_vram_release

                try:
                    await asyncio.to_thread(
                        wait_for_nvml_vram_release,
                        {rec.pid},
                        target_gpu_uuids=rec.gpu_uuids or None,
                        nvml_backend=self.nvml_backend,
                        timeout_s=10.0,
                    )
                except Exception:
                    logger.warning(
                        "NVML VRAM barrier failed for orphaned ephemeral worker pid=%s",
                        rec.pid,
                        exc_info=True,
                    )

        self.boot_recovery_report = await self.recovery.replay(
            power_restorer=_restore_power,
            router_resumer=self._resume_journal_configs,
            auth_restorer=_restore_auth,
            lease_cleaner=_clean_orphaned_lease,
            ephemeral_worker_cleaner=_clean_ephemeral_worker,
        )
        self._pending_boot_pause_replay = bool(self.recovery.load().paused_configs)

        # 4. Load plugins, start lease reaper, EgressWatchdog, telemetry & router SSE
        self.plugin_manager.load_all(daemon_port=settings.daemon_port)
        self.lease_manager.start()
        proxy_url = await self.egress_watchdog.start()
        self.hf_client.proxy_url = proxy_url
        self.update_manager.proxy_url = proxy_url
        if start_telemetry:
            self.telemetry.start()
        if start_router_sse:
            self.router_client.start_event_stream(
                on_event=self._on_router_event,
                on_idle=self._on_router_idle,
            )

    async def shutdown(self) -> None:
        """Stop control-plane background loops cleanly WITHOUT stopping sibling llama-swap."""
        for job in self.download_manager.list_jobs():
            if job.status in {"queued", "downloading"}:
                try:
                    await self.download_manager.cancel_or_remove(job.job_id)
                except Exception:
                    logger.warning("Failed to cancel download job %s during shutdown", job.job_id, exc_info=True)
        install_tasks = list(getattr(self, "_engine_install_tasks", {}).values())
        pending_tasks = list(self.background_tasks) + install_tasks
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        await self.lease_manager.stop()
        await self.telemetry.stop()
        await self.router_client.stop_event_stream()
        await self.egress_watchdog.stop()
        await self.plugin_http_client.aclose()
        await self.db.close()


def create_app(
    *,
    workspace: Workspace | None = None,
    nvml_backend: Any | None = None,
    router_base_url: str | None = None,
    config_validator: ConfigValidator | None = None,
    start_telemetry: bool = True,
    start_router_sse: bool = True,
    allowed_lan_hosts: set[str] | None = None,
) -> FastAPI:
    """Create the hardened Chassis FastAPI control-plane application."""
    ws = workspace or Workspace()
    state = DaemonState(
        workspace=ws,
        nvml_backend=nvml_backend,
        router_base_url=router_base_url,
        config_validator=config_validator,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await state.startup(
            start_telemetry=start_telemetry,
            start_router_sse=start_router_sse,
        )
        try:
            yield
        finally:
            await state.shutdown()

    app = FastAPI(title="Chassis Control Plane", version=__version__, lifespan=lifespan)
    app.state.chassis = state

    def _get_settings() -> SettingsConfig:
        return state.config_store.load_settings()

    app.add_middleware(
        ControlPlaneSecurityMiddleware,
        settings_provider=_get_settings,
        secrets_store=state.secrets,
        allowed_lan_hosts=allowed_lan_hosts,
        plugin_token_lookup=state.lookup_plugin_token,
    )

    @app.get("/api/v1/health", dependencies=[Depends(allow_authenticated)])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "router_connected": state.router_client.state.connected,
            "chassis_home": str(state.workspace.root.resolve()),
        }

    app.include_router(hardware_routes.router)
    app.include_router(engines_routes.router)
    app.include_router(configs_routes.router)
    app.include_router(roles_routes.router)
    app.include_router(router_routes.router)
    app.include_router(library_routes.router)
    app.include_router(bench_routes.router)
    app.include_router(updates_routes.router)
    app.include_router(leases_routes.router)
    app.include_router(provenance_routes.router)
    app.include_router(plugins_routes.router)
    app.include_router(system_routes.router)
    app.include_router(ws_routes.router)

    # Mount compiled React 19 SPA static bundle (`src/chassis/web/dist/`) when present
    web_dist = Path(__file__).resolve().parents[1] / "web" / "dist"
    if web_dist.is_dir():
        assets_dir = web_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/") or full_path.startswith("plugins/"):
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (web_dist / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and web_dist.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            index_file = web_dist / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=404, detail="Web UI bundle not built")
            return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

    return app
