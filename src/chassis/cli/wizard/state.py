"""Shared wizard configuration schema, auto-detectors, and deterministic workspace initializer."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import secrets as py_secrets
import shutil
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from chassis.cli.wizard.installer import (
    ProvisionReport,
    clone_and_build_component,
    ensure_uv_installed,
)
from chassis.core.config_store import ConfigStore, read_yaml
from chassis.core.models import (
    ComponentLock,
    HardwareProfile,
    PendingDownload,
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
from chassis.engines.registry import EngineRegistry, build_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.egress_watchdog import EgressWatchdog
from chassis.library.hf_downloader import HuggingFaceClient, load_starter_models


def detect_local_binaries(
    *,
    workspace: Workspace | None = None,
    registry: EngineRegistry | None = None,
) -> dict[str, str]:
    """Detect existing router/engine binaries already available on PATH from component manifests."""
    reg = registry or build_registry(workspace)
    found: dict[str, str] = {}
    for comp in reg.list_components():
        for exe in comp.provisioning.binary_names:
            path = shutil.which(exe)
            if path:
                found[comp.id] = str(Path(path).resolve())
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


def parse_hf_link(raw: str) -> tuple[str, str | None]:
    """Parse a Hugging Face repo ID or URL (e.g. `https://huggingface.co/org/repo[/blob/main/file.gguf]`)."""
    cleaned = raw.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Expected 'owner/repo' or a Hugging Face URL, got {raw!r}")
    repo_id = f"{parts[0]}/{parts[1]}"
    filename: str | None = None
    if len(parts) >= 5 and parts[2] in {"blob", "resolve"}:
        filename = "/".join(parts[4:])
    return repo_id, filename


def quick_scan_model_roots(
    roots: list[str],
    *,
    limit: int = 200,
    registry: EngineRegistry | None = None,
) -> list[Path]:
    """Fast non-hashing scan for existing model files using manifest `accepts[].detect.extensions`."""
    reg = registry or build_registry()
    exts: set[str] = set()
    for manifest in reg.list_manifests():
        for acc in manifest.accepts:
            for ext in acc.detect.extensions:
                exts.add(ext.lower())
    if not exts:
        exts = {".gguf", ".basalt", ".strata", ".ninfer"}
    found: list[Path] = []
    for raw in roots:
        root = Path(raw).expanduser()
        if not root.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                low = fname.lower()
                if low.startswith("mmproj") or low.endswith(".part") or fname.startswith("."):
                    continue
                if Path(low).suffix in exts:
                    found.append(Path(dirpath) / fname)
                    if len(found) >= limit:
                        return found
    return found


def build_default_power_profiles(hw: HardwareProfile) -> list[PowerProfile]:
    """Seed Silent (~65%), Balanced (~80%), and Max Perf (100%) profiles clamped to NVML bounds."""
    silent: dict[str, int] = {}
    balanced: dict[str, int] = {}
    max_perf: dict[str, int] = {}

    for gpu in hw.gpus:
        default_w = gpu.power_default_w or gpu.power_max_w or 300.0
        min_w = gpu.power_min_w or max(100.0, default_w * 0.5)
        max_w = gpu.power_max_w or default_w

        def _clamp(val: float, lo: float = min_w, hi: float = max_w) -> int:
            return int(round(max(lo, min(hi, val))))

        silent[gpu.pci_bus_id] = _clamp(default_w * 0.65)
        balanced[gpu.pci_bus_id] = _clamp(default_w * 0.80)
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
    selected_starter_model: str = "skip"  # legacy single-select; merged with selected_starter_models
    selected_starter_models: list[str] = Field(default_factory=list)
    custom_hf_url: str | None = None  # legacy single custom HF URL; merged with custom_hf_urls
    custom_hf_urls: list[str] = Field(default_factory=list)
    download_models_now: bool = True
    provision_local: bool = False
    install_uv: bool = True
    install_router: bool = True
    install_engines: bool = True
    ignore_system_binaries: bool = False
    sandbox_profile: SandboxProfile = "direct"
    power_enabled: bool = False
    power_psu_cap_w: int | None = None
    power_profiles: list[PowerProfile] | None = None
    daemon_host: str | None = None
    router_host: str | None = None
    daemon_port: int = Field(default=8420, ge=1024, le=65535)
    router_port: int = Field(default=8080, ge=1024, le=65535)
    network_mode: Literal["localhost", "lan", "tailscale"] = "localhost"
    lan_enabled: bool | None = None
    allowed_lan_hosts: list[str] = Field(default_factory=list)
    require_router_api_key: bool | None = None
    custom_router_api_key: str | None = None
    custom_admin_token: str | None = None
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

    def effective_starter_models(self) -> list[str]:
        """Return deduplicated list of chosen starter model IDs (excluding 'skip' and 'custom_hf')."""
        items: list[str] = []
        for mid in self.selected_starter_models:
            if mid and mid not in {"skip", "custom_hf"} and mid not in items:
                items.append(mid)
        if (
            self.selected_starter_model
            and self.selected_starter_model not in {"skip", "custom_hf"}
            and self.selected_starter_model not in items
        ):
            items.append(self.selected_starter_model)
        return items

    def effective_custom_hf_urls(self) -> list[str]:
        """Return deduplicated list of custom Hugging Face repo IDs or URLs."""
        items: list[str] = []
        for url in self.custom_hf_urls:
            cleaned = url.strip()
            if cleaned and cleaned not in items:
                items.append(cleaned)
        if self.custom_hf_url and self.custom_hf_url.strip():
            cleaned = self.custom_hf_url.strip()
            if cleaned not in items:
                items.append(cleaned)
        return items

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
    selected_starter_models: list[str] = Field(default_factory=list)
    starter_model_status: str = "skipped"
    starter_model_path: str | None = None
    downloaded_model_paths: list[str] = Field(default_factory=list)
    provision_results: list[dict[str, Any]] = Field(default_factory=list)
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
    provision_local: bool = False,
    on_status: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> WizardApplySummary:
    """Apply WizardConfig deterministically to `CHASSIS_HOME`, optionally provisioning uv/repos/builds/models."""

    starter_ids = cfg.effective_starter_models()
    custom_urls = cfg.effective_custom_hf_urls()
    should_download_now = download_starter and cfg.download_models_now
    effective_provision = bool(provision_local or cfg.provision_local)

    # Compute total progress steps for smooth ProgressBar updates
    total_steps = 5  # workspace, hardware, settings/db/auth, model handling, artifact scan
    if effective_provision:
        if cfg.install_uv:
            total_steps += 1
        if cfg.install_router:
            total_steps += 1
        if cfg.install_engines:
            total_steps += len(cfg.selected_engines)
    if cfg.run_smoke_test:
        total_steps += 1
    current_step = 0

    def _emit(msg: str, *, advance: bool = False) -> None:
        nonlocal current_step
        if advance:
            current_step = min(total_steps, current_step + 1)
        if on_status is not None:
            on_status(msg)
        if on_progress is not None:
            on_progress(current_step, total_steps, msg)
        if on_log is not None:
            on_log(f"==> {msg}")

    _emit("Initializing CHASSIS_HOME workspace layout...", advance=True)
    ws = Workspace(cfg.chassis_home)
    ws.ensure_layout()
    store = ConfigStore(ws)
    secrets = SecretsStore(ws)

    lan_on = cfg.effective_lan_enabled()
    ts_on = cfg.effective_tailscale_enabled()

    # 1. Hardware probe first so NVML power bounds can seed clamped Power Profiles
    _emit("Saving hardware profile...", advance=True)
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
    settings.daemon_host = (cfg.daemon_host or "").strip() or ("0.0.0.0" if lan_on else "127.0.0.1")
    settings.router_host = (cfg.router_host or "").strip() or ("0.0.0.0" if lan_on else "127.0.0.1")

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
    _emit("Running SQLite WAL database migrations...", advance=True)
    async with Database(ws.db_path) as db:
        await db.migrate()

    # 5. Networking & auth.yaml / admin token generation for LAN or Tailscale exposure
    generated_key: str | None = None
    generated_admin: str | None = None
    want_router_key = (
        cfg.require_router_api_key
        if cfg.require_router_api_key is not None
        else (lan_on or ts_on)
    )
    if want_router_key and not secrets.load_auth_keys():
        custom_rk = (cfg.custom_router_api_key or "").strip() or None
        generated_key, _hashed = secrets.add_router_api_key(plaintext_key=custom_rk)
        secrets.set_secret("CHASSIS_ROUTER_API_KEY", generated_key)
    if lan_on:
        custom_adm = (cfg.custom_admin_token or "").strip()
        if custom_adm:
            generated_admin = custom_adm
            secrets.set_secret("CHASSIS_ADMIN_TOKEN", generated_admin)
        elif not secrets.get_secret("CHASSIS_ADMIN_TOKEN"):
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

    # 7b. Optional real provisioning: uv, llama-swap, and git-clone + local builds for selected engines
    provision_report = ProvisionReport()
    if effective_provision:
        if cfg.install_uv:
            _emit("Setting up uv toolchain...", advance=True)
            uv_res = await ensure_uv_installed(on_log=on_log)
            provision_report.tasks.append(uv_res)

        if cfg.install_router:
            _emit("Setting up llama-swap router...", advance=True)
            swap_res = await clone_and_build_component(
                "llama-swap",
                ws,
                store,
                hw,
                existing_binary=recorded_bins.get("llama-swap"),
                on_stage=lambda m: _emit(m),
                on_log=on_log,
            )
            provision_report.tasks.append(swap_res)
            if swap_res.binary_path:
                recorded_bins["llama-swap"] = swap_res.binary_path
                provision_report.installed_binaries["llama-swap"] = swap_res.binary_path

        if cfg.install_engines:
            for comp_id in cfg.selected_engines:
                _emit(f"Setting up engine {comp_id}...", advance=True)
                eng_res = await clone_and_build_component(
                    comp_id,
                    ws,
                    store,
                    hw,
                    existing_binary=recorded_bins.get(comp_id),
                    on_stage=lambda m: _emit(m),
                    on_log=on_log,
                )
                provision_report.tasks.append(eng_res)
                if eng_res.binary_path:
                    recorded_bins[comp_id] = eng_res.binary_path
                    provision_report.installed_binaries[comp_id] = eng_res.binary_path

    doctor_results: dict[str, str] = {}
    if cfg.run_smoke_test:
        _emit("Running engine doctor() health checks...", advance=True)
        reg = build_registry(ws)
        for comp_id in cfg.selected_engines:
            if comp_id in recorded_bins:
                _emit(f"Running doctor() check for {comp_id}...")
                try:
                    adapter = reg.get(comp_id)
                    doc = await adapter.doctor(Path(recorded_bins[comp_id]), hw)
                    doctor_results[comp_id] = "PASS" if doc.healthy else f"WARN: {doc.summary}"
                except Exception as exc:
                    doctor_results[comp_id] = f"ERR: {exc}"

    # 8. Optional starter model(s) and custom Hugging Face model(s)
    starter_status = "skipped"
    starter_path: str | None = None
    downloaded_paths: list[str] = []
    statuses: list[str] = []

    _emit("Processing selected models...", advance=True)
    for raw_url in custom_urls:
        repo_id, fname = parse_hf_link(raw_url)
        pending = PendingDownload(
            repo_id=repo_id,
            filename=fname,
            file_pattern=fname or "*.gguf",
            label=f"Custom HF: {repo_id}",
            starter_id="custom_hf",
            engine_hint=cfg.selected_engines[0] if cfg.selected_engines else None,
        )
        if not any(p.repo_id == pending.repo_id and p.filename == pending.filename for p in settings.pending_downloads):
            settings.pending_downloads.append(pending)
            store.save_settings(settings)
        statuses.append(f"queued for Web UI ({repo_id})")

    catalog = load_starter_models(include_upcoming=True)
    for mid in starter_ids:
        if should_download_now:
            st, path = await _download_starter_model(
                mid,
                ws,
                secrets,
                settings.egress_allowlist,
                hf_client=hf_client,
                on_status=lambda m: _emit(m),
            )
            statuses.append(st)
            if path:
                downloaded_paths.append(path)
                if starter_path is None:
                    starter_path = path
        else:
            entry = next((m for m in catalog if str(m.get("id")) == mid), None)
            if entry and entry.get("hf_repo"):
                pending = PendingDownload(
                    repo_id=str(entry["hf_repo"]),
                    file_pattern=str(entry.get("hf_file_pattern") or "*.gguf"),
                    label=str(entry.get("name") or mid),
                    starter_id=mid,
                    engine_hint=(entry.get("recommended_engines") or [None])[0],
                )
                if not any(p.starter_id == pending.starter_id for p in settings.pending_downloads):
                    settings.pending_downloads.append(pending)
                    store.save_settings(settings)
                statuses.append(f"queued for Web UI ({entry['hf_repo']})")
            else:
                statuses.append("deferred (download disabled)")

    if statuses:
        starter_status = statuses[0] if len(statuses) == 1 else "; ".join(statuses)

    # 9. Scan managed + zero-copy external model roots (and standalone mmproj/vision/media files)
    _emit("Scanning local & external model directories...", advance=True)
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
        selected_starter_model=starter_ids[0] if starter_ids else ("custom_hf" if custom_urls else "skip"),
        selected_starter_models=starter_ids,
        starter_model_status=starter_status,
        starter_model_path=starter_path,
        downloaded_model_paths=downloaded_paths,
        provision_results=[
            {
                "task_id": t.task_id,
                "label": t.label,
                "status": t.status,
                "detail": t.detail,
                "binary_path": t.binary_path,
            }
            for t in provision_report.tasks
        ],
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
    provision_local: bool | None = None,
) -> WizardApplySummary:
    return asyncio.run(
        apply_wizard_config(
            cfg,
            hardware=hardware,
            nvml_backend=nvml_backend,
            hf_client=hf_client,
            download_starter=download_starter,
            provision_local=cfg.provision_local if provision_local is None else provision_local,
        )
    )
