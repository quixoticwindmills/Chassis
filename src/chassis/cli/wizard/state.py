"""Shared wizard configuration schema, auto-detectors, and deterministic workspace initializer."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import secrets as py_secrets
import shutil
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from chassis.core.config_store import ConfigStore, read_yaml
from chassis.core.models import (
    ComponentLock,
    HardwareProfile,
    PowerProfile,
    RigMode,
    RoleDefinition,
    RolesConfig,
    SandboxProfile,
    _default_role_definitions,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.engines.registry import build_default_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.egress_watchdog import EgressWatchdog
from chassis.library.hf_downloader import HuggingFaceClient, load_starter_models


def detect_local_binaries() -> dict[str, str]:
    """Detect existing router/engine binaries already available on PATH."""
    candidates = {
        "llama-swap": ("llama-swap",),
        "llama.cpp:baseline": ("llama-server",),
        "strata:baseline": ("strata",),
        "strata:basalt": ("basalt",),
        "strata:basalt-ampere": ("basalt",),
        "ninfer:official": ("ninfer-serve",),
    }
    found: dict[str, str] = {}
    for comp, names in candidates.items():
        for exe in names:
            path = shutil.which(exe)
            if path:
                found[comp] = str(Path(path).resolve())
                break
    return found


def detect_local_lan_ip() -> str | None:
    """Best-effort detection of the host's primary LAN IPv4 address (no outbound packets)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return str(ip)
    except OSError:
        pass
    return None


def detect_tailscale_hostname() -> str | None:
    """Detect this node's Tailscale MagicDNS hostname via `tailscale status --json` if available."""
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        return None
    try:
        proc = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode != 0:
            return None
        payload = json.loads(proc.stdout)
        dns_name = payload.get("Self", {}).get("DNSName")
        if isinstance(dns_name, str) and dns_name.strip():
            return dns_name.strip().rstrip(".")
    except Exception:
        pass
    return None


def build_default_power_profiles(hw: HardwareProfile) -> list[PowerProfile]:
    """Seed Silent (~70%), Balanced (~85%), and Max Perf (100%) profiles clamped to NVML bounds."""
    silent: dict[str, int] = {}
    balanced: dict[str, int] = {}
    max_perf: dict[str, int] = {}

    for gpu in hw.gpus:
        default_w = gpu.power_default_w or gpu.power_max_w or 300.0
        min_w = gpu.power_min_w or max(100.0, default_w * 0.5)
        max_w = gpu.power_max_w or default_w

        def _clamp(val: float, lo: float = min_w, hi: float = max_w) -> int:
            return int(round(max(lo, min(hi, val))))

        silent[gpu.pci_bus_id] = _clamp(default_w * 0.70)
        balanced[gpu.pci_bus_id] = _clamp(default_w * 0.85)
        max_perf[gpu.pci_bus_id] = _clamp(default_w)

    return [
        PowerProfile(id="silent", label="Silent", limits_w=silent),
        PowerProfile(id="balanced", label="Balanced", limits_w=balanced),
        PowerProfile(id="max_perf", label="Max Perf", limits_w=max_perf),
    ]


class WizardConfig(BaseModel):
    """Canonical configuration produced by interactive `chassis init` or `--non-interactive --config`."""

    chassis_home: str | None = None
    external_model_roots: list[str] = Field(default_factory=list)
    hf_token: str | None = None
    role_definitions: list[RoleDefinition] = Field(default_factory=_default_role_definitions)
    selected_engines: list[str] = Field(default_factory=lambda: ["llama.cpp:baseline"])
    local_binaries: dict[str, str] = Field(default_factory=dict)
    selected_starter_model: str = "skip"  # "skip" is always option #1
    sandbox_profile: SandboxProfile = "direct"
    power_enabled: bool = False
    power_psu_cap_w: int | None = None
    power_profiles: list[PowerProfile] | None = None
    daemon_port: int = Field(default=8420, ge=1024, le=65535)
    router_port: int = Field(default=8080, ge=1024, le=65535)
    network_mode: Literal["localhost", "lan", "tailscale"] = "localhost"
    lan_enabled: bool | None = None
    allowed_lan_hosts: list[str] = Field(default_factory=list)
    tailscale_enabled: bool | None = None
    tailscale_hostname: str | None = None
    display_gpu_headroom_mib: int = 1024
    headless_gpu_headroom_mib: int = 256
    run_smoke_test: bool = False

    def effective_lan_enabled(self) -> bool:
        if self.lan_enabled is not None:
            return self.lan_enabled
        return self.network_mode == "lan"

    def effective_tailscale_enabled(self) -> bool:
        if self.tailscale_enabled is not None:
            return self.tailscale_enabled
        return self.network_mode == "tailscale"

    def effective_network_label(self) -> str:
        lan = self.effective_lan_enabled()
        ts = self.effective_tailscale_enabled()
        if lan and ts:
            return "lan+tailscale"
        if ts:
            return "tailscale"
        if lan:
            return "lan"
        return "localhost"


class WizardApplySummary(BaseModel):
    chassis_home: str
    gpu_count: int
    p2p_ready: bool
    external_roots_added: list[str] = Field(default_factory=list)
    missing_external_roots: list[str] = Field(default_factory=list)
    scanned_artifacts: int = 0
    scanned_media_companions: int = 0
    hf_token_saved: bool = False
    role_ids: list[str] = Field(default_factory=list)
    api_role_ids: list[str] = Field(default_factory=list)
    selected_engines: list[str] = Field(default_factory=list)
    detected_binaries: dict[str, str] = Field(default_factory=dict)
    doctor_results: dict[str, str] = Field(default_factory=dict)
    selected_starter_model: str = "skip"
    starter_model_status: str = "skipped"
    starter_model_path: str | None = None
    sandbox_profile: SandboxProfile = "direct"
    power_enabled: bool = False
    power_profile_names: list[str] = Field(default_factory=list)
    daemon_port: int = 8420
    router_port: int = 8080
    network_mode: str = "localhost"
    allowed_lan_hosts: list[str] = Field(default_factory=list)
    tailscale_hostname: str | None = None
    generated_router_api_key: str | None = None
    generated_admin_token: str | None = None
    tailscale_commands: list[str] = Field(default_factory=list)
    smoke_status: str = "skipped"


def load_wizard_config_yaml(path: Path) -> WizardConfig:
    data = read_yaml(path)
    return WizardConfig.model_validate(data)


async def _download_starter_model(
    model_id: str,
    ws: Workspace,
    secrets: SecretsStore,
    allowlist: list[str],
    *,
    hf_client: HuggingFaceClient | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[str, str | None]:
    """Download a chosen starter model via EgressWatchdog + HuggingFaceClient, failing gracefully if offline."""
    catalog = load_starter_models(include_upcoming=True)
    entry = next((m for m in catalog if str(m.get("id")) == model_id), None)
    if entry is None:
        return f"deferred (unknown starter id: {model_id})", None
    repo_id = str(entry.get("hf_repo") or "").strip()
    if not repo_id:
        return "deferred (no Hugging Face repo configured yet)", None
    pattern = str(entry.get("hf_file_pattern") or "*.gguf")

    async def _progress(evt: dict[str, Any]) -> None:
        if on_status is None:
            return
        done_mb = int(evt.get("downloaded_bytes", 0)) / (1024 * 1024)
        total_b = int(evt.get("total_bytes", 0))
        if total_b > 0:
            pct = min(100.0, (int(evt.get("downloaded_bytes", 0)) / total_b) * 100.0)
            on_status(f"Downloading starter model {repo_id}: {done_mb:.1f} MiB ({pct:.0f}%)...")
        else:
            on_status(f"Downloading starter model {repo_id}: {done_mb:.1f} MiB...")

    watchdog: EgressWatchdog | None = None
    try:
        if hf_client is not None:
            client = hf_client
        else:
            watchdog = EgressWatchdog(allowlist=allowlist)
            await watchdog.start()
            client = HuggingFaceClient(
                ws,
                secrets,
                proxy_url=watchdog.proxy_url,
                on_progress=_progress,
            )

        if on_status:
            on_status(f"Resolving starter model files in {repo_id}...")
        files = await client.list_repo_files(repo_id)
        matched = [
            f
            for f in files
            if f.get("path") and fnmatch.fnmatch(Path(str(f["path"])).name, pattern)
        ]
        if not matched:
            return f"deferred (no file matching {pattern} in {repo_id})", None
        chosen = matched[0]
        filename = str(chosen["path"])
        expected_sha = chosen.get("sha256")
        if on_status:
            on_status(f"Downloading {filename} from {repo_id}...")
        result = await client.download_file(
            repo_id,
            filename,
            expected_sha256=str(expected_sha) if expected_sha else None,
        )
        return "downloaded", str(result.dest_path)
    except Exception as exc:
        return f"deferred ({exc})", None
    finally:
        if watchdog is not None:
            await watchdog.stop()


async def apply_wizard_config(
    cfg: WizardConfig,
    *,
    hardware: HardwareProfile | None = None,
    nvml_backend: Any | None = None,
    hf_client: HuggingFaceClient | None = None,
    download_starter: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> WizardApplySummary:
    """Apply WizardConfig deterministically to `CHASSIS_HOME`, SQLite DB, settings, auth, lockfile & roles."""

    def _emit(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

    _emit("Initializing CHASSIS_HOME workspace layout...")
    ws = Workspace(cfg.chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)

    lan_on = cfg.effective_lan_enabled()
    ts_on = cfg.effective_tailscale_enabled()

    # 1. Hardware probe first so NVML power bounds can seed clamped Power Profiles
    _emit("Saving hardware profile...")
    settings = store.load_settings()
    settings.display_gpu_headroom_mib = cfg.display_gpu_headroom_mib
    settings.headless_gpu_headroom_mib = cfg.headless_gpu_headroom_mib
    hw = hardware or probe_hardware(settings, nvml_backend=nvml_backend)
    store.save_hardware(hw)

    # 2. Settings (Roles, Engines, Power Profiles, Ports, Networking, Sandbox, External Roots)
    _emit("Writing settings, roles, power profiles & networking...")
    settings.sandbox_default = cfg.sandbox_profile
    settings.power_enabled = cfg.power_enabled
    settings.power_psu_cap_w = cfg.power_psu_cap_w
    if cfg.power_profiles is not None:
        settings.power_profiles = list(cfg.power_profiles)
    elif cfg.power_enabled and hw.gpus:
        settings.power_profiles = build_default_power_profiles(hw)
    if cfg.role_definitions:
        settings.role_definitions = list(cfg.role_definitions)
    if cfg.selected_engines:
        settings.selected_engines = list(cfg.selected_engines)

    settings.daemon_port = cfg.daemon_port
    settings.router_port = cfg.router_port
    settings.lan_enabled = lan_on
    settings.tailscale_enabled = ts_on
    settings.tailscale_hostname = cfg.tailscale_hostname.strip() if (ts_on and cfg.tailscale_hostname) else None
    settings.daemon_host = "0.0.0.0" if lan_on else "127.0.0.1"
    settings.router_host = "0.0.0.0" if lan_on else "127.0.0.1"

    lan_hosts = [h.strip() for h in cfg.allowed_lan_hosts if h.strip()]
    if lan_on and not lan_hosts:
        detected_ip = detect_local_lan_ip()
        if detected_ip:
            lan_hosts.append(detected_ip)
    settings.allowed_lan_hosts = lan_hosts

    added_roots: list[str] = []
    missing_roots: list[str] = []
    for raw_root in cfg.external_model_roots:
        p = Path(raw_root).expanduser().resolve()
        if p.is_dir():
            p_str = str(p)
            if p_str not in settings.external_model_roots:
                settings.external_model_roots.append(p_str)
            added_roots.append(p_str)
        else:
            missing_roots.append(raw_root)
    store.save_settings(settings)

    # 3. Optional HF_TOKEN saved into chmod 0600 secrets.env
    hf_saved = False
    if cfg.hf_token and cfg.hf_token.strip():
        secrets.set_secret("HF_TOKEN", cfg.hf_token.strip())
        hf_saved = True

    # 4. SQLite WAL migrations
    _emit("Running SQLite WAL database migrations...")
    async with Database(ws.db_path) as db:
        await db.migrate()

    # 5. Networking & auth.yaml / admin token generation for LAN or Tailscale exposure
    generated_key: str | None = None
    generated_admin: str | None = None
    if (lan_on or ts_on) and not secrets.load_auth_keys():
        generated_key, _hashed = secrets.add_router_api_key()
        secrets.set_secret("CHASSIS_ROUTER_API_KEY", generated_key)
    if lan_on and not secrets.get_secret("CHASSIS_ADMIN_TOKEN"):
        generated_admin = f"chs_admin_{py_secrets.token_urlsafe(24)}"
        secrets.set_secret("CHASSIS_ADMIN_TOKEN", generated_admin)

    ts_cmds: list[str] = []
    if ts_on:
        ts_cmds = [
            f"tailscale serve --bg --https=443 http://127.0.0.1:{settings.daemon_port}",
            f"tailscale serve --bg --https=8443 http://127.0.0.1:{settings.router_port}",
        ]

    # 6. Default Named Rig Operating Modes (roles.yaml) if missing
    if not ws.roles_yaml.exists():
        store.save_roles(
            RolesConfig(
                active_mode="daily_driver",
                modes={
                    "daily_driver": RigMode(label="Daily Driver", power_profile="balanced", roles={}),
                    "max_throughput": RigMode(label="Max Perf", power_profile="max_perf", roles={}),
                    "eval_mode": RigMode(
                        label="Eval Mode",
                        power_profile="balanced",
                        disable_ttl_eviction=True,
                        roles={},
                    ),
                },
            )
        )

    # 7. Persist local binary paths into upstream.lock.json & run gated doctor() checks
    lock = store.load_upstream_lock()
    recorded_bins: dict[str, str] = {}
    for comp_id, raw_bin in cfg.local_binaries.items():
        if not raw_bin or not raw_bin.strip():
            continue
        bp = Path(raw_bin).expanduser().resolve()
        if bp.is_file():
            comp_lock = lock.components.get(comp_id) or ComponentLock()
            comp_lock.local_binary = str(bp)
            lock.components[comp_id] = comp_lock
            recorded_bins[comp_id] = str(bp)
    if recorded_bins:
        store.save_upstream_lock(lock)

    doctor_results: dict[str, str] = {}
    if cfg.run_smoke_test:
        reg = build_default_registry()
        for comp_id in cfg.selected_engines:
            if comp_id in recorded_bins:
                _emit(f"Running doctor() check for {comp_id}...")
                try:
                    adapter = reg.get(comp_id)
                    doc = await adapter.doctor(Path(recorded_bins[comp_id]), hw)
                    doctor_results[comp_id] = "PASS" if doc.healthy else f"WARN: {doc.summary}"
                except Exception as exc:
                    doctor_results[comp_id] = f"ERR: {exc}"

    # 8. Optional starter model download (executed only after review commit)
    starter_status = "skipped"
    starter_path: str | None = None
    if cfg.selected_starter_model and cfg.selected_starter_model != "skip":
        if download_starter:
            starter_status, starter_path = await _download_starter_model(
                cfg.selected_starter_model,
                ws,
                secrets,
                settings.egress_allowlist,
                hf_client=hf_client,
                on_status=on_status,
            )
        else:
            starter_status = "deferred (download disabled)"

    # 9. Scan managed + zero-copy external model roots (and standalone mmproj/vision/media files)
    _emit("Scanning local & external model directories...")
    art_reg = ArtifactRegistry(ws, store)
    scanned = art_reg.scan(compute_sha256=False)
    media_companions = art_reg.scan_media_companions()

    smoke_status = "skipped"
    if cfg.run_smoke_test:
        if doctor_results and scanned:
            all_ok = all(v == "PASS" for v in doctor_results.values())
            smoke_status = "doctor_pass_ready" if all_ok else "doctor_warnings"
        elif doctor_results:
            all_ok = all(v == "PASS" for v in doctor_results.values())
            smoke_status = "doctor_pass_no_models" if all_ok else "doctor_warnings"
        else:
            smoke_status = "deferred_no_engine_binary"

    return WizardApplySummary(
        chassis_home=str(ws.root),
        gpu_count=len(hw.gpus),
        p2p_ready=hw.p2p_ready,
        external_roots_added=added_roots,
        missing_external_roots=missing_roots,
        scanned_artifacts=len(scanned),
        scanned_media_companions=len(media_companions),
        hf_token_saved=hf_saved,
        role_ids=[r.id for r in settings.role_definitions],
        api_role_ids=[r.id for r in settings.role_definitions if r.api_exposed],
        selected_engines=list(cfg.selected_engines),
        detected_binaries=recorded_bins,
        doctor_results=doctor_results,
        selected_starter_model=cfg.selected_starter_model,
        starter_model_status=starter_status,
        starter_model_path=starter_path,
        sandbox_profile=cfg.sandbox_profile,
        power_enabled=cfg.power_enabled,
        power_profile_names=[p.label for p in settings.power_profiles] if cfg.power_enabled else [],
        daemon_port=settings.daemon_port,
        router_port=settings.router_port,
        network_mode=cfg.effective_network_label(),
        allowed_lan_hosts=settings.allowed_lan_hosts,
        tailscale_hostname=settings.tailscale_hostname,
        generated_router_api_key=generated_key,
        generated_admin_token=generated_admin,
        tailscale_commands=ts_cmds,
        smoke_status=smoke_status,
    )


def apply_wizard_config_sync(
    cfg: WizardConfig,
    *,
    hardware: HardwareProfile | None = None,
    nvml_backend: Any | None = None,
    hf_client: HuggingFaceClient | None = None,
    download_starter: bool = True,
) -> WizardApplySummary:
    return asyncio.run(
        apply_wizard_config(
            cfg,
            hardware=hardware,
            nvml_backend=nvml_backend,
            hf_client=hf_client,
            download_starter=download_starter,
        )
    )
