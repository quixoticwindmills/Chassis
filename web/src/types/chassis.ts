export type ThemeId = "dark" | "light" | "catppuccin" | "tokyo-night" | "nord";

export interface GpuInfo {
  index: number;
  pool: string;
  name: string;
  gpu_uuid: string;
  pci_bus_id: string;
  sm_major: number;
  sm_minor: number;
  sm_arch: string;
  vram_total_mib: number;
  vram_usable_mib: number;
  display_attached: boolean;
  reserved_headroom_mib: number;
  pcie_gen: number | null;
  pcie_width: number | null;
  pcie_curr_gen?: number | null;
  pcie_curr_width?: number | null;
  power_min_w: number | null;
  power_max_w: number | null;
  power_default_w: number | null;
  bar1_total_mib?: number | null;
  rebar_enabled?: boolean | null;
  persistence_mode?: boolean | null;
  driver_model?: string | null;
  numa_node?: number | null;
  memory_bus_width_bits?: number | null;
  mem_max_clock_mhz?: number | null;
}

export interface P2PLink {
  src_gpu_uuid: string;
  dst_gpu_uuid: string;
  src_pci_bus_id: string;
  dst_pci_bus_id: string;
  p2p_read_supported: boolean;
  p2p_write_supported: boolean;
  nvlink_supported?: boolean;
  topology_level?: string | null;
  status: "ok" | "unsupported" | "error";
}

export interface CpuInfo {
  model_name: string;
  arch: string;
  physical_cores: number;
  logical_cores: number;
  recommended_threads: number;
  simd_flags: string[];
  numa_nodes: number;
}

export interface RuntimeReadiness {
  glibc_version: string | null;
  cublas_13_available: boolean | null;
  cublas_12_available: boolean | null;
  nvcc_version?: string | null;
  kernel_module_type?: string | null;
  kernel_p2p_unlocked?: boolean | null;
  memlock_unlimited: boolean;
  memlock_limit_mib: number | null;
  dev_shm_mib: number | null;
  bwrap_available: boolean;
  systemd_user_available: boolean;
  warnings: string[];
}

export interface HardwareProfile {
  os_name: string;
  os_release: string;
  driver_version: string | null;
  cuda_version: string | null;
  gpus: GpuInfo[];
  p2p_links: P2PLink[];
  p2p_ready: boolean;
  host_memory: {
    ram_total_mib: number;
    ram_usable_mib: number;
    ram_available_mib: number;
    swap_total_mib: number;
  };
  cpu?: CpuInfo | null;
  runtime_readiness?: RuntimeReadiness | null;
}

export interface LiveGpuTelemetry {
  gpu_uuid: string;
  pci_bus_id: string;
  vram_used_mib: number;
  vram_total_mib: number;
  temp_c: number | null;
  fan_pct: number | null;
  power_w: number | null;
  power_limit_w: number | null;
  throttle_mask: number;
  gpu_util_pct?: number | null;
  mem_util_pct?: number | null;
}

export interface LiveHostTelemetry {
  ram_total_mib: number;
  ram_used_mib: number;
  ram_available_mib: number;
  swap_used_mib: number;
  cpu_pct: number;
}

export interface PowerProfile {
  id: string;
  label: string;
  limits_w: Record<string, number>;
}

export interface PendingDownload {
  repo_id: string;
  filename?: string | null;
  file_pattern?: string;
  label?: string;
  starter_id?: string | null;
  engine_hint?: string | null;
}

export interface SettingsConfig {
  schema_version: number;
  daemon_host: string;
  daemon_port: number;
  router_host: string;
  router_port: number;
  lan_enabled: boolean;
  allowed_lan_hosts: string[];
  tailscale_enabled: boolean;
  tailscale_hostname: string | null;
  require_local_auth?: boolean;
  require_remote_auth?: boolean;
  router_auth_enabled?: boolean | null;
  display_gpu_headroom_mib: number;
  headless_gpu_headroom_mib: number;
  host_ram_reserve_mib: number;
  external_model_roots: string[];
  egress_allowlist: string[];
  power_enabled: boolean;
  power_psu_cap_w: number | null;
  power_profiles: PowerProfile[];
  active_power_profile: string | null;
  sandbox_default: "direct" | "linux_bwrap_offline";
  ui_theme: string;
  temp_warn_c: number;
  temp_crit_c: number;
  selected_engines?: string[];
  pending_downloads?: PendingDownload[];
  vram_drift_threshold_pct: number;
}

export type ArtifactFormat = string;

export interface ModelArtifact {
  artifact_id: string;
  name: string;
  path: string;
  root_id: string | null;
  format: ArtifactFormat;
  size_bytes: number;
  sha256: string;
  arch: string | null;
  quant: string | null;
  quant_scheme?: string | null;
  quant_bits?: number | null;
  quant_meta?: Record<string, unknown>;
  n_layer: number | null;
  n_head_kv: number | null;
  head_dim: number | null;
  n_ctx_train: number | null;
  mmproj_path: string | null;
  drafter_path: string | null;
  metadata: Record<string, unknown>;
}

export type CompanionKind = "mmproj" | "vision" | "audio" | "media" | "drafter" | "abliteration";

export interface CompanionAsset {
  asset_id: string;
  kind: CompanionKind;
  name: string;
  path: string;
  size_bytes: number;
  sha256: string | null;
  hf_repo: string | null;
  variant_ids: string[];
  auto_discovered?: boolean;
}

export interface DiscoveredMediaFile {
  kind: CompanionKind;
  name: string;
  path: string;
  size_bytes: number;
  root_id: string;
}

export interface ModelFamily {
  family_id: string;
  name: string;
  origin: string;
  hf_repo: string | null;
  arch: string | null;
  params: string;
  default_template_id: string | null;
  default_mmproj_path: string | null;
  companions: CompanionAsset[];
  default_tags?: string[];
  has_vision?: boolean;
  has_audio?: boolean;
  artifact_ids: string[];
  variants: ModelArtifact[];
}

export interface SamplerSettings {
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  min_p: number | null;
  repeat_penalty: number | null;
  presence_penalty: number | null;
  frequency_penalty: number | null;
  seed: number | null;
}

export type ProtocolType = "openai" | "anthropic";
export type SandboxProfile = "direct" | "linux_bwrap_offline";
export type ConfigStatus = "ready" | "uncalibrated" | "needs_recalibration" | "disabled";
export type OffloadStrategy = "vram_only" | "moe_ram_offload" | "tiered_ssd_offload";

export interface ConfigScheduling {
  evict_cost: number;
  ttl_seconds: number;
  preload: boolean;
}
export interface ConfigGpuBinding { pool: string; pci_bus_id: string; gpu_uuid: string; }
export interface ConfigPlacement {
  gpus: ConfigGpuBinding[];
  offload_strategy: OffloadStrategy;
  calibration_margin_pct: number;
  observed_peak_mib: Record<string, number>;
  calibrated_capacities_mib: Record<string, number>;
}
export interface ConfigRuntime {
  n_ctx: number;
  parallel: number;
  kv_quant: { k: string; v: string };
  chat_template_id: string | null;
  enable_vision: boolean;
  mmproj_path: string | null;
  enable_drafter?: boolean;
  drafter_path?: string | null;
  enable_abliteration?: boolean;
  abliteration_path?: string | null;
  abliteration_mode?: "auto" | "decensor" | "control_vector";
  abliteration_scale?: number | null;
  quality_shortcuts: string[];
  strip_params: string[];
  loaded_loras: { id: number; lora_id: string; default_scale: number }[];
  extra_args: string[];
  engine_config_overrides: Record<string, unknown>;
  extra_env: Record<string, string>;
}

export interface RunConfig {
  schema_version: number;
  config_id: string;
  display_name: string | null;
  enabled: boolean;
  starred: boolean;
  expose_in_api: boolean;
  tags: string[];
  reasoning_mode: string;
  sampler: SamplerSettings;
  power_profile: string | null;
  power_limits_w: Record<string, number>;
  status: ConfigStatus;
  artifact_id: string;
  engine_component: string;
  protocols: ProtocolType[];
  sandbox_profile: SandboxProfile;
  scheduling: ConfigScheduling;
  placement: ConfigPlacement;
  runtime: ConfigRuntime;
  drift_reasons: string[];
  tight_headroom_warning: boolean;
}

export interface ApiRole {
  id: string;
  label: string;
  color: string;
  desc: string;
  config_id: string | null;
}

export interface RolesConfig {
  schema_version: 2;
  roles: ApiRole[];
}

export interface RouterStatus {
  process: {
    running: boolean;
    pid: number | null;
    mode: string;
    listen_addr: string;
    config_path: string;
  };
  live: {
    connected: boolean;
    in_flight_requests: number;
    in_flight_by_model: Record<string, number>;
    model_states: Record<string, string>;
    paused_all?: boolean;
    paused_models?: string[];
    active_profile: string | null;
    recent_stats: unknown[];
    last_stats?: Record<string, unknown> | null;
  };
  pending_staged: boolean;
}

export interface EngineAcceptRule {
  format: string;
  detect?: {
    extensions?: string[];
    directory_markers?: string[];
    required_files?: string[];
    config_json_markers?: Record<string, unknown>;
    [key: string]: unknown;
  };
  quants_allow?: string[] | null;
  quants_deny?: string[];
  min_sm_by_quant?: Record<string, [number, number]>;
  quant_schemes?: string[];
  companions?: Record<
    string,
    {
      formats?: string[];
      flag?: string | null;
      when?: string | null;
      capability?: string | null;
    }
  >;
  [key: string]: unknown;
}

export interface EngineMemorySpec {
  kv_default: string;
  kv_aliases: Record<string, string>;
  kv_bits_per_element: Record<string, number>;
  supports_asymmetric_kv: boolean;
  offload_strategies: string[];
}

export interface EngineTuningKnob {
  name: string;
  tier?: "quick" | "reasonable" | "exhaustive" | string;
  flag?: string[];
  flag_true?: string[];
  flag_false?: string[];
  override_key?: string | null;
  env_key?: string | null;
  applies_to?: string | null;
  values?: unknown[];
  default?: unknown;
  quality_shortcut_when_not?: unknown[];
  min_sm?: Record<string, [number, number]>;
  [key: string]: unknown;
}

export interface EngineSummary {
  id: string;
  component: string;
  family: string;
  variant: string;
  display_name: string;
  description: string;
  tier: "core" | "specialized" | "user" | string;
  extends: string | null;
  default_on_match: boolean;
  priority: number;
  supported_formats: string[];
  accepts: EngineAcceptRule[];
  protocols: string[];
  check_endpoint: string;
  startup_timeout_s: number;
  has_reasoning?: boolean;
  exclusive_gpu_pool_default?: boolean;
  lora_capability: string;
  lora_routing_mode: string;
  hardware: Record<string, unknown>;
  runtime_prereqs: Record<string, unknown>;
  memory: EngineMemorySpec;
  tuning_knobs: EngineTuningKnob[];
  matches_hardware: boolean;
  prereq_warnings: string[];
  installed: boolean;
  active_version: string | null;
  local_binary: string | null;
  sources: string[];
  repo?: string;
  github_url?: string;
  releases_url?: string;
}

export interface PoolCompatibility {
  pool: string;
  gpu_name: string;
  sm_arch: string;
  status: "optimal" | "compatible" | "missing_prereqs" | "incompatible";
  reasons: string[];
}

export interface CompatibilityResult {
  engine_id: string;
  status: "optimal" | "compatible" | "missing_prereqs" | "incompatible";
  rank_score: number;
  reasons: string[];
  prereq_warnings: string[];
  per_pool: Record<string, PoolCompatibility>;
  recommended_flags: string[];
}

export interface DownloadJob {
  job_id: string;
  repo_id: string;
  filename?: string | null;
  family_slug?: string | null;
  variant_slug?: string | null;
  status: "queued" | "downloading" | "completed" | "failed" | "cancelled" | string;
  bytes_downloaded: number;
  total_bytes: number;
  dest_dir?: string | null;
  error?: string | null;
  files?: {
    path: string;
    size_bytes: number;
    downloaded_bytes: number;
    status: string;
    dest_path?: string | null;
  }[];
  created_at?: string;
  finished_at?: string | null;
}

export interface VramDriftAlert {
  config_id: string;
  pool: string;
  gpu_uuid: string;
  observed_peak_mib: number;
  live_vram_mib: number;
  excess_pct: number;
}

export interface EnginesListPayload {
  engines: EngineSummary[];
  router_meta?: { repo: string; github_url: string; releases_url: string };
  default_for_hardware: string[];
}

export interface AdapterMeta {
  component: string;
  family: string;
  variant: string;
  supported_formats?: ArtifactFormat[];
  protocols: string[];
  lora_capability: string;
  matches_hardware: boolean;
  repo?: string;
  github_url?: string;
  releases_url?: string;
}

export interface ComponentLock {
  repo?: string | null;
  active_version?: string | null;
  previous_version?: string | null;
  local_binary?: string | null;
  versions?: Record<string, { asset: string; url: string; sha256: string }>;
}

export interface StagedCandidate {
  component: string;
  version: string;
  verdict?: "pass" | "warn" | "fail" | string | null;
  assessed_at: string | null;
  binary_path: string | null;
  staged_at?: string | null;
  binary_relpath?: string | null;
  sha256?: string | null;
}

export interface EngineInstallJob {
  job_id: string;
  engine_id: string;
  status: "queued" | "running" | "done" | "skipped" | "warn" | "failed" | string;
  stage?: string | null;
  logs?: string[];
  result?: Record<string, unknown> | null;
  error?: string | null;
  created_at?: string;
  updated_at?: string;
}

export interface ChassisRecipe {
  schema_version: number;
  type: "chassis_recipe" | string;
  engine_component: string;
  engine_version?: string;
  offload_strategy: "vram_only" | "moe_ram_offload" | "tiered_ssd_offload" | string;
  n_ctx: number;
  parallel: number;
  kv_quant: { k: string; v: string };
  quality_shortcuts: string[];
  extra_args: string[];
  reference_model?: string;
  reference_quant?: string;
}

export interface UpdatesPayload {
  upstream_lock: {
    components: Record<string, ComponentLock>;
  };
  staged_candidates?: Record<string, StagedCandidate[]>;
  router_meta?: { repo: string; github_url: string; releases_url: string };
  adapters: AdapterMeta[];
}

export interface MatrixRow {
  [key: string]: string | number | boolean | null | undefined;
  model?: string;
  quant?: string;
  engine?: string;
  engine_version?: string;
  gpu?: string;
  offload_mode?: string;
  n_ctx?: number;
  parallel?: number;
  prompt_fill?: number;
  kv_quant?: string;
  power_cap_w?: number | null;
  power_caps_json?: string;
  power_profile?: string;
  config_id?: string;
  cold_ttft_ms?: number | null;
  prefill_tps?: number | null;
  decode_tps?: number | null;
  peak_vram_mib?: number | null;
  peak_ram_mib?: number | null;
  toks_per_watt?: number | null;
  sanity_pass?: boolean | number | null;
  quality_shortcuts?: string;
  source?: "local" | "community";
  artifact_sha256?: string;
}

export type BenchmarkMatrixRow = MatrixRow;

export interface ChatTemplateRecord {
  schema_version: number;
  template_id: string;
  family_id: string | null;
  source: string;
  path: string;
  sha256: string;
  created_at?: string;
  dialect: {
    jinja2_ok: boolean;
    minja_ok: boolean;
    supports_thinking?: boolean;
    supports_tools?: boolean;
    warnings?: string[];
    errors?: string[];
    rendered_preview?: string;
    [key: string]: unknown;
  };
}

export interface LoraRecord {
  lora_id: string;
  name: string;
  path: string;
  format: string;
  base_arch: string | null;
  rank: number | null;
  sha256: string;
}

export interface PluginDescriptor {
  id: string;
  name: string;
  version: string;
  tab_label: string;
  icon: string;
  route: string;
  iframe_src?: string | null;
  mount_mode: "proxy_first_party" | "sandboxed_iframe";
  permissions: string[];
}

export interface MemorySimulation {
  weights_mib: number;
  kv_cache_mib: number;
  compute_overhead_mib: number;
  estimated_vram_mib: number;
  estimated_ram_mib: number;
  target_vram_mib: number;
  target_ram_mib: number;
  fits_vram: boolean;
  fits_ram: boolean;
}

export interface AuditEvent {
  id: number;
  ts: string;
  category: string;
  actor: string;
  action: string;
  target: string | null;
  details: Record<string, unknown>;
}

export interface SystemStatus {
  power_enabled: boolean;
  power_setting_enabled: boolean;
  active_power_profile: string | null;
  boot_drift: {
    drifted: boolean;
    driver_changed?: [string | null, string | null] | null;
    gpus_added?: string[];
    gpus_removed?: string[];
    pci_bus_shifts?: Record<string, [string, string]>;
    p2p_changed?: [boolean, boolean] | null;
    affected_configs?: Record<string, string[]> | string[];
  } | null;
  boot_recovery: {
    was_dirty: boolean;
    restored_power?: string[];
    resumed_configs?: string[];
    cleaned_leases?: string[];
  } | null;
  egress_proxy_url: string | null;
}

export interface NetworkAuthKeyInfo {
  index: number;
  hash_prefix: string;
  is_internal_admin: boolean;
}

export interface NetworkAuthStatus {
  admin_token_configured: boolean;
  authenticated_via?: string;
  require_remote_auth: boolean;
  require_local_auth: boolean;
  router_auth_enabled: boolean;
  router_auth_setting: boolean | null;
  router_auth_file_exists: boolean;
  router_keys: NetworkAuthKeyInfo[];
  local_ips: string[];
}

export type CoreTab =
  | "launchpad"
  | "models"
  | "engines"
  | "benchmarks"
  | "rig"
  | "network"
  | "settings"
  | `plugin:${string}`;
