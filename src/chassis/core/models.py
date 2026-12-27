"""Canonical Pydantic v2 domain models and configuration schemas for Chassis."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_PCI_FULL_RE = re.compile(
    r"^(?:([0-9a-fA-F]{4,8}):)?([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-7])$"
)
_SLOT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def normalize_pci_bus_id(value: str | bytes) -> str:
    """Strictly validate and normalize a PCI bus ID to lowercase `0000:bb:dd.f` form."""
    raw = value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else str(value)
    raw = raw.strip().rstrip("\x00")
    match = _PCI_FULL_RE.match(raw)
    if not match:
        raise ValueError(f"Invalid PCI bus ID: {raw!r} (expected format 0000:bb:dd.f)")
    domain, bus, dev, fn = match.groups()
    domain_norm = (domain[-4:].zfill(4) if domain else "0000").lower()
    return f"{domain_norm}:{bus.zfill(2).lower()}:{dev.zfill(2).lower()}.{fn.lower()}"


# ---------------------------------------------------------------------------
# Hardware & Topology
# ---------------------------------------------------------------------------


class P2PLink(BaseModel):
    src_gpu_uuid: str
    dst_gpu_uuid: str
    src_pci_bus_id: str
    dst_pci_bus_id: str
    p2p_read_supported: bool = False
    p2p_write_supported: bool = False
    p2p_atomic_supported: bool = False
    nvlink_supported: bool = False
    topology_level: str | None = None
    status: Literal["ok", "unsupported", "error"] = "unsupported"

    @field_validator("src_pci_bus_id", "dst_pci_bus_id", mode="before")
    @classmethod
    def _norm_pci(cls, v: Any) -> str:
        return normalize_pci_bus_id(v)


class GpuInfo(BaseModel):
    index: int
    pool: str
    name: str
    gpu_uuid: str
    pci_bus_id: str
    sm_major: int
    sm_minor: int
    sm_arch: str
    vram_total_mib: int
    vram_usable_mib: int
    display_attached: bool = False
    reserved_headroom_mib: int = 256
    pcie_gen: int | None = None
    pcie_width: int | None = None
    pcie_curr_gen: int | None = None
    pcie_curr_width: int | None = None
    power_min_w: float | None = None
    power_max_w: float | None = None
    power_default_w: float | None = None
    bar1_total_mib: int | None = None
    rebar_enabled: bool | None = None
    persistence_mode: bool | None = None
    driver_model: str | None = None  # "wddm" | "tcc" on Windows
    numa_node: int | None = None
    memory_bus_width_bits: int | None = None
    mem_max_clock_mhz: int | None = None

    @field_validator("pci_bus_id", mode="before")
    @classmethod
    def _norm_pci(cls, v: Any) -> str:
        return normalize_pci_bus_id(v)


class HostMemoryInfo(BaseModel):
    ram_total_mib: int
    ram_usable_mib: int
    ram_available_mib: int
    swap_total_mib: int = 0
    zram_total_mib: int = 0


class CpuInfo(BaseModel):
    model_name: str = ""
    arch: str = ""
    physical_cores: int = 1
    logical_cores: int = 1
    recommended_threads: int = 1
    simd_flags: list[str] = Field(default_factory=list)
    numa_nodes: int = 1


class RuntimeReadiness(BaseModel):
    glibc_version: str | None = None
    cublas_13_available: bool | None = None
    cublas_12_available: bool | None = None
    nvcc_version: str | None = None
    kernel_module_type: str | None = None  # "open" | "proprietary" | "unknown"
    kernel_p2p_unlocked: bool | None = None
    uv_available: bool = False
    git_available: bool = False
    cmake_available: bool = False
    go_available: bool = False
    cargo_available: bool = False
    memlock_unlimited: bool = False
    memlock_limit_mib: int | None = None
    dev_shm_mib: int | None = None
    bwrap_available: bool = False
    systemd_user_available: bool = False
    warnings: list[str] = Field(default_factory=list)


class HardwareProfile(BaseModel):
    schema_version: int = 1
    probed_at: str = Field(default_factory=utc_now_iso)
    os_name: str
    os_release: str = ""
    driver_version: str | None = None
    cuda_version: str | None = None
    gpus: list[GpuInfo] = Field(default_factory=list)
    p2p_links: list[P2PLink] = Field(default_factory=list)
    p2p_pairs: list[tuple[int, int]] = Field(default_factory=list)
    p2p_ready: bool = False
    host_memory: HostMemoryInfo
    cpu: CpuInfo | None = None
    runtime_readiness: RuntimeReadiness | None = None

    def gpu_by_uuid(self, uuid: str) -> GpuInfo | None:
        for gpu in self.gpus:
            if gpu.gpu_uuid == uuid:
                return gpu
        return None

    def gpu_by_pci(self, pci_bus_id: str) -> GpuInfo | None:
        norm = normalize_pci_bus_id(pci_bus_id)
        for gpu in self.gpus:
            if gpu.pci_bus_id == norm:
                return gpu
        return None


# ---------------------------------------------------------------------------
# Model Artifacts, Slots, VirtualAliases, Roles
# ---------------------------------------------------------------------------


ArtifactFormat = str
ProtocolType = Literal["openai", "anthropic"]
SlotStatus = Literal["ready", "uncalibrated", "needs_recalibration", "disabled"]
SandboxProfile = Literal["direct", "linux_bwrap_offline"]
OffloadStrategy = Literal["vram_only", "moe_ram_offload", "tiered_ssd_offload"]


class ModelArtifact(BaseModel):
    schema_version: int = 1
    artifact_id: str
    name: str
    path: str
    root_id: str | None = None
    format: ArtifactFormat
    size_bytes: int
    sha256: str = ""
    content_sha256: str | None = None
    arch: str | None = None
    quant: str | None = None
    quant_scheme: str | None = None
    quant_bits: float | None = None
    quant_meta: dict[str, Any] = Field(default_factory=dict)
    n_layer: int | None = None
    n_head_kv: int | None = None
    head_dim: int | None = None
    n_ctx_train: int | None = None
    n_expert: int | None = None
    n_expert_used: int | None = None
    mmproj_path: str | None = None
    drafter_path: str | None = None
    ple_table_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if self.quant_scheme and not self.quant:
            self.quant = self.quant_scheme
        elif self.quant and not self.quant_scheme:
            self.quant_scheme = self.quant


class SlotScheduling(BaseModel):
    evict_cost: int = 10
    ttl_seconds: int = 900
    preload: bool = False


class SlotGpuBinding(BaseModel):
    pool: str
    pci_bus_id: str
    gpu_uuid: str

    @field_validator("pci_bus_id", mode="before")
    @classmethod
    def _norm_pci(cls, v: Any) -> str:
        return normalize_pci_bus_id(v)


class SlotPlacement(BaseModel):
    gpus: list[SlotGpuBinding] = Field(default_factory=list)
    offload_strategy: OffloadStrategy = "vram_only"
    calibration_margin_pct: int = Field(default=12, ge=0, le=100)
    observed_peak_mib: dict[str, int] = Field(default_factory=dict)
    calibrated_capacities_mib: dict[str, int] = Field(default_factory=dict)


class KvQuant(BaseModel):
    k: str = "q8_0"
    v: str = "q8_0"


class LoadedLora(BaseModel):
    id: int = Field(ge=0)
    lora_id: str
    default_scale: float = 0.0


class SlotRuntime(BaseModel):
    n_ctx: int = Field(default=8192, gt=0)
    parallel: int = Field(default=1, ge=1)
    kv_quant: KvQuant = Field(default_factory=KvQuant)
    chat_template_id: str | None = None
    enable_vision: bool = True
    mmproj_path: str | None = None
    enable_drafter: bool = False
    drafter_path: str | None = None
    quality_shortcuts: list[str] = Field(default_factory=list)
    strip_params: list[str] = Field(default_factory=list)
    loaded_loras: list[LoadedLora] = Field(default_factory=list)
    extra_args: list[str] = Field(default_factory=list)
    engine_config_overrides: dict[str, Any] = Field(default_factory=dict)
    extra_env: dict[str, str] = Field(default_factory=dict)


class VirtualAlias(BaseModel):
    alias_id: str
    strip_params: list[str] = Field(default_factory=list)
    set_params: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_parameterized(self) -> bool:
        return bool(self.set_params)


class SamplerSettings(BaseModel):
    temperature: float | None = Field(default=None, ge=0.0, le=5.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.0, le=5.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = None


class SlotConfig(BaseModel):
    schema_version: int = 1
    slot_id: str
    display_name: str | None = None
    enabled: bool = True
    starred: bool = False
    role_id: str | None = None
    reasoning_mode: str = "off"
    sampler: SamplerSettings = Field(default_factory=SamplerSettings)

    @field_validator("slot_id")
    @classmethod
    def _validate_slot_id(cls, v: str) -> str:
        val = v.strip()
        if ".." in val or not _SLOT_ID_RE.match(val):
            raise ValueError(
                f"Invalid slot_id {v!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._:-]{{0,127}}$ with no '..'"
            )
        return val
    status: SlotStatus = "uncalibrated"
    artifact_id: str
    engine_component: str
    protocols: list[ProtocolType] = Field(default_factory=lambda: ["openai"])
    sandbox_profile: SandboxProfile = "direct"
    scheduling: SlotScheduling = Field(default_factory=SlotScheduling)
    placement: SlotPlacement = Field(default_factory=SlotPlacement)
    runtime: SlotRuntime = Field(default_factory=SlotRuntime)
    virtual_aliases: list[VirtualAlias] = Field(default_factory=list)
    drift_reasons: list[str] = Field(default_factory=list)
    tight_headroom_warning: bool = False


class RigMode(BaseModel):
    label: str
    power_profile: str | None = None
    disable_ttl_eviction: bool = False
    roles: dict[str, str] = Field(default_factory=dict)


class RolesConfig(BaseModel):
    schema_version: int = 1
    active_mode: str = "daily_driver"
    modes: dict[str, RigMode] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Upstream Lockfile
# ---------------------------------------------------------------------------


class ComponentVersion(BaseModel):
    platform: str
    asset: str
    url: str
    sha256: str
    install_dir: str
    binary_relpath: str


class ComponentLock(BaseModel):
    repo: str | None = None
    family: str | None = None
    requires: dict[str, Any] = Field(default_factory=dict)
    active_version: str | None = None
    previous_version: str | None = None
    local_binary: str | None = None
    versions: dict[str, ComponentVersion] = Field(default_factory=dict)


class UpstreamLock(BaseModel):
    schema_version: int = 1
    components: dict[str, ComponentLock] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Global Settings
# ---------------------------------------------------------------------------


class RoleDefinition(BaseModel):
    id: str
    label: str
    color: str = "#60a5fa"
    api_exposed: bool = True
    desc: str = ""


class PowerProfile(BaseModel):
    id: str
    label: str
    limits_w: dict[str, int] = Field(default_factory=dict)


class PendingDownload(BaseModel):
    repo_id: str
    filename: str | None = None
    file_pattern: str = "*.gguf"
    label: str = ""
    starter_id: str | None = None
    engine_hint: str | None = None


CompanionKind = Literal["mmproj", "vision", "audio", "media", "drafter"]


class CompanionAsset(BaseModel):
    asset_id: str
    kind: CompanionKind = "mmproj"
    format: str | None = None
    name: str
    path: str
    size_bytes: int = 0
    sha256: str | None = None
    hf_repo: str | None = None
    variant_ids: list[str] = Field(default_factory=list)


class ModelFamilyRecord(BaseModel):
    family_id: str
    name: str
    origin: str = ""
    hf_repo: str | None = None
    arch: str | None = None
    params: str = ""
    default_template_id: str | None = None
    default_mmproj_path: str | None = None
    companions: list[CompanionAsset] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)


class ModelFamiliesConfig(BaseModel):
    schema_version: int = 1
    families: list[ModelFamilyRecord] = Field(default_factory=list)


def _default_role_definitions() -> list[RoleDefinition]:
    return [
        RoleDefinition(
            id="chatting",
            label="Chatting",
            color="#38bdf8",
            api_exposed=True,
            desc="Everyday conversation, Q&A & general assistant",
        ),
        RoleDefinition(
            id="coding",
            label="Coding",
            color="#60a5fa",
            api_exposed=True,
            desc="Code generation, tool calling & agentic harnesses",
        ),
        RoleDefinition(
            id="research",
            label="Research",
            color="#f472b6",
            api_exposed=True,
            desc="Deep synthesis, document reading & long-context analysis",
        ),
        RoleDefinition(
            id="creative",
            label="Creative",
            color="#f59e0b",
            api_exposed=True,
            desc="Long-form prose, editing & storytelling",
        ),
        RoleDefinition(
            id="planning",
            label="Planning",
            color="#a78bfa",
            api_exposed=True,
            desc="Deep reasoning, architecture & multi-step analysis",
        ),
        RoleDefinition(
            id="fast",
            label="Fast",
            color="#2dd4bf",
            api_exposed=True,
            desc="Low-latency utility, routing & quick lookups",
        ),
        RoleDefinition(
            id="experimental",
            label="Experimental",
            color="#94a3b8",
            api_exposed=False,
            desc="Organization-only sandbox for A/B configs",
        ),
    ]


def _default_power_profiles() -> list[PowerProfile]:
    return [
        PowerProfile(id="silent", label="Silent", limits_w={}),
        PowerProfile(id="balanced", label="Balanced", limits_w={}),
        PowerProfile(id="max_perf", label="Max Perf", limits_w={}),
    ]


class SettingsConfig(BaseModel):
    schema_version: int = 1
    daemon_host: str = "127.0.0.1"
    daemon_port: int = 8420
    router_host: str = "127.0.0.1"
    router_port: int = 8080
    auto_start_router: bool = True
    lan_enabled: bool = False
    allowed_lan_hosts: list[str] = Field(default_factory=list)
    tailscale_enabled: bool = False
    tailscale_hostname: str | None = None
    display_gpu_headroom_mib: int = Field(default=1024, ge=0)
    headless_gpu_headroom_mib: int = Field(default=256, ge=0)
    host_ram_reserve_mib: int = Field(default=4096, ge=0)
    external_model_roots: list[str] = Field(default_factory=list)
    egress_allowlist: list[str] = Field(
        default_factory=lambda: [
            "huggingface.co",
            "*.huggingface.co",
            "*.hf.co",
            "github.com",
            "api.github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "releases.githubusercontent.com",
        ]
    )
    power_enabled: bool = False
    power_psu_cap_w: int | None = None
    power_profiles: list[PowerProfile] = Field(default_factory=_default_power_profiles)
    active_power_profile: str | None = None
    sandbox_default: SandboxProfile = "direct"
    ui_theme: str = "dark"
    temp_warn_c: int = Field(default=65, ge=30, le=95)
    temp_crit_c: int = Field(default=80, ge=40, le=105)
    role_definitions: list[RoleDefinition] = Field(default_factory=_default_role_definitions)
    selected_engines: list[str] = Field(default_factory=lambda: ["llama.cpp:baseline"])
    pending_downloads: list[PendingDownload] = Field(default_factory=list)
    vram_drift_threshold_pct: float = Field(default=10.0, gt=0.0)
    allow_engine_python_hooks: bool = False
    require_local_auth: bool = False

    @property
    def bind_mode(self) -> str:
        """'localhost' when daemon binds loopback, else 'non-localhost'."""
        return "localhost" if self.daemon_host.strip().lower() in {"127.0.0.1", "localhost", "::1", "[::1]"} else "non-localhost"


# ---------------------------------------------------------------------------
# Ecosystem: Plugins, Leases, Recovery Journal
# ---------------------------------------------------------------------------


class PluginUiConfig(BaseModel):
    tab_label: str
    icon: str = "puzzle"
    route: str
    mount_mode: Literal["proxy_first_party", "sandboxed_iframe"] = "sandboxed_iframe"


class PluginRuntimeConfig(BaseModel):
    upstream_url: str | None = None
    managed_cmd: list[str] | None = None


class PluginManifest(BaseModel):
    schema_version: int = 1
    id: str
    name: str
    version: str
    chassis_api_range: str = ">=1.0.0 <2.0.0"
    ui: PluginUiConfig
    runtime: PluginRuntimeConfig = Field(default_factory=PluginRuntimeConfig)
    permissions: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _validate_plugin_id(cls, v: str) -> str:
        from chassis.core.paths import validate_safe_segment

        return validate_safe_segment(v, field_name="plugin_id", allow_dot_inside=False)


class LeaseRecord(BaseModel):
    lease_id: str
    mode: Literal["router_exclusive", "ephemeral_worker"]
    owner: str
    target_slot_id: str | None = None
    target_pools: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    expires_at: str
    worker_port: int | None = None
    worker_pid: int | None = None
    worker_start_time: float | None = None
    scoped_auth_active: bool = False
    power_profile: str | None = None


class EphemeralWorkerRecord(BaseModel):
    worker_id: str
    pid: int = 0
    pgid: int | None = None
    systemd_scope: str | None = None
    win_job_name: str | None = None
    stop_event_name: str | None = None
    port: int = 0
    gpu_uuids: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=utc_now_iso)


class RecoveryJournal(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: int = 1
    updated_at: str | None = None
    baseline_power_limits_w: dict[str, int] = Field(default_factory=dict)
    paused_slots: list[str] = Field(default_factory=list)
    auth_yaml_backup_path: str | None = None
    active_leases: dict[str, LeaseRecord] = Field(default_factory=dict)
    ephemeral_workers: dict[str, EphemeralWorkerRecord] = Field(default_factory=dict)

    @field_validator("baseline_power_limits_w", mode="before")
    @classmethod
    def _norm_pci_keys(cls, v: Any) -> dict[str, int]:
        if not isinstance(v, dict):
            return {}
        return {normalize_pci_bus_id(k): int(val) for k, val in v.items()}

    def is_dirty(self) -> bool:
        return bool(
            self.baseline_power_limits_w
            or self.paused_slots
            or self.auth_yaml_backup_path
            or self.active_leases
            or self.ephemeral_workers
        )
