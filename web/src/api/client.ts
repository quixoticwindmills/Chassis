import type {
  AuditEvent,
  ChassisRecipe,
  ChatTemplateRecord,
  CompanionAsset,
  CompanionKind,
  CompatibilityResult,
  DiscoveredMediaFile,
  DownloadJob,
  EngineInstallJob,
  EnginesListPayload,
  EngineSummary,
  HardwareProfile,
  LoraRecord,
  MatrixRow,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  NetworkAuthStatus,
  PluginDescriptor,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  ApiRole,
  RunConfig,
  SystemStatus,
  UpdatesPayload,
} from "../types/chassis";

const ADMIN_TOKEN_STORAGE_KEY = "chassis_admin_token";

type AuthRequiredListener = () => void;
const authRequiredListeners = new Set<AuthRequiredListener>();

export function getAdminToken(): string | null {
  try {
    return window.sessionStorage.getItem(ADMIN_TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setAdminToken(token: string): void {
  const trimmed = token.trim();
  try {
    if (trimmed) {
      window.sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(ADMIN_TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function clearAdminToken(): void {
  setAdminToken("");
}

export function onAuthRequired(listener: AuthRequiredListener): () => void {
  authRequiredListeners.add(listener);
  return () => {
    authRequiredListeners.delete(listener);
  };
}

export function notifyAuthRequired(): void {
  authRequiredListeners.forEach((fn) => fn());
}

export function authHeaders(extra?: HeadersInit): Record<string, string> {
  const headers: Record<string, string> = {};
  const token = getAdminToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  if (extra) {
    const incoming = new Headers(extra);
    incoming.forEach((v, k) => {
      headers[k] = v;
    });
  }
  return headers;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(init?.headers),
    },
  });
  if (res.status === 401) {
    authRequiredListeners.forEach((fn) => fn());
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHardware: () => req<HardwareProfile>("/api/v1/hardware"),
  rescanHardware: () =>
    req<{
      hardware: HardwareProfile;
      drifted: boolean;
      affected_configs: Record<string, string[]> | string[];
    }>("/api/v1/hardware/rescan", { method: "POST" }),
  getSettings: () => req<SettingsConfig>("/api/v1/settings"),
  saveSettings: (s: SettingsConfig) =>
    req<SettingsConfig>("/api/v1/settings", { method: "PUT", body: JSON.stringify(s) }),
  getSystemStatus: () => req<SystemStatus>("/api/v1/system/status"),
  getAuditEvents: (category?: string, limit = 80) =>
    req<{ events: AuditEvent[] }>(
      `/api/v1/audit?limit=${limit}${category ? `&category=${encodeURIComponent(category)}` : ""}`,
    ),

  getConfigs: () => req<RunConfig[]>("/api/v1/configs"),
  getConfig: (configId: string) =>
    req<RunConfig>(`/api/v1/configs/${encodeURIComponent(configId)}`),
  exportConfigYaml: async (configId: string): Promise<string> => {
    const res = await fetch(
      `/api/v1/configs/${encodeURIComponent(configId)}/export`,
      { headers: authHeaders() },
    );
    if (res.status === 401) authRequiredListeners.forEach((fn) => fn());
    if (!res.ok) throw new Error(`Failed to export config: ${res.status} ${res.statusText}`);
    return res.text();
  },
  createConfig: (config: RunConfig) =>
    req<RunConfig>("/api/v1/configs", { method: "POST", body: JSON.stringify(config) }),
  updateConfig: (configId: string, config: RunConfig) =>
    req<RunConfig>(`/api/v1/configs/${encodeURIComponent(configId)}`, {
      method: "PUT",
      body: JSON.stringify(config),
    }),
  deleteConfig: (configId: string) =>
    req<{ deleted: boolean; config_id: string; unpinned_roles: string[] }>(
      `/api/v1/configs/${encodeURIComponent(configId)}`,
      { method: "DELETE" },
    ),
  recalibrateConfig: (configId: string) =>
    req<{ config_id: string; run_id: string; status: string }>(
      `/api/v1/configs/${encodeURIComponent(configId)}/recalibrate`,
      { method: "POST" },
    ),

  getRoles: () => req<RolesConfig>("/api/v1/roles"),
  updateRoles: (roles: RolesConfig) =>
    req<RolesConfig>("/api/v1/roles", { method: "PUT", body: JSON.stringify(roles) }),
  createRole: (role: ApiRole) =>
    req<ApiRole>("/api/v1/roles", { method: "POST", body: JSON.stringify(role) }),
  updateRole: (roleId: string, role: ApiRole) =>
    req<ApiRole>(`/api/v1/roles/${encodeURIComponent(roleId)}`, {
      method: "PUT",
      body: JSON.stringify(role),
    }),
  deleteRole: (roleId: string) =>
    req<{ deleted: boolean; role_id: string }>(
      `/api/v1/roles/${encodeURIComponent(roleId)}`,
      { method: "DELETE" },
    ),

  getRouterStatus: () => req<RouterStatus>("/api/v1/router/status"),
  applyRouterConfig: (force = false) =>
    req<{ status: string; validated: boolean; warnings: string[]; pending_staged: boolean }>(
      "/api/v1/router/apply",
      { method: "POST", body: JSON.stringify({ force }) },
    ),
  pauseRouter: (configId?: string) =>
    req<{ paused: string[] }>("/api/v1/router/pause", {
      method: "POST",
      body: JSON.stringify({ config_id: configId ?? null }),
    }),
  resumeRouter: (configId?: string) =>
    req<{ resumed: string[] }>("/api/v1/router/resume", {
      method: "POST",
      body: JSON.stringify({ config_id: configId ?? null }),
    }),
  chatTest: (payload: {
    model: string;
    prompt?: string;
    max_tokens?: number;
    temperature?: number;
  }) =>
    req<{
      choices?: { message?: { content?: string; reasoning_content?: string } }[];
      [key: string]: unknown;
    }>("/api/v1/router/chat-test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  warmConfig: (configId: string) =>
    req<{ config_id: string; warmed: boolean; status_code: number }>(
      `/api/v1/router/configs/${encodeURIComponent(configId)}/warm`,
      { method: "POST" },
    ),
  warmRole: (roleId: string) =>
    req<{ config_id: string; warmed: boolean; status_code: number }>(
      `/api/v1/router/roles/${encodeURIComponent(roleId)}/warm`,
      { method: "POST" },
    ),

  getNetworkAuth: () => req<NetworkAuthStatus>("/api/v1/network/auth"),
  updateAdminToken: (payload: { token?: string | null; generate?: boolean; clear?: boolean }) =>
    req<{ admin_token_configured: boolean; token: string | null }>("/api/v1/network/admin-token", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  createRouterApiKey: (key?: string | null) =>
    req<{ key: string; hash_prefix: string }>("/api/v1/network/router-keys", {
      method: "POST",
      body: JSON.stringify({ key: key ?? null }),
    }),
  deleteRouterApiKey: (hashPrefix: string) =>
    req<{ deleted: string; remaining_count: number }>(
      `/api/v1/network/router-keys/${encodeURIComponent(hashPrefix)}`,
      { method: "DELETE" },
    ),

  getArtifacts: () => req<{ artifacts: ModelArtifact[] }>("/api/v1/artifacts"),
  scanArtifacts: () =>
    req<{ artifacts: ModelArtifact[]; count: number }>("/api/v1/artifacts/scan", {
      method: "POST",
    }),
  addExternalRoot: (path: string) =>
    req<{ external_model_roots: string[] }>("/api/v1/artifacts/roots", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  removeExternalRoot: (path: string) =>
    req<{ external_model_roots: string[] }>("/api/v1/artifacts/roots", {
      method: "DELETE",
      body: JSON.stringify({ path }),
    }),
  getFamilies: () => req<{ families: ModelFamily[] }>("/api/v1/families"),
  updateFamilyTags: (familyId: string, tags: string[], syncExisting = true) =>
    req<{ families: ModelFamily[]; updated_config_ids: string[] }>(
      `/api/v1/families/${encodeURIComponent(familyId)}/tags`,
      { method: "PUT", body: JSON.stringify({ tags, sync_existing: syncExisting }) },
    ),
  getDiscoveredMedia: () => req<{ media: DiscoveredMediaFile[] }>("/api/v1/artifacts/media"),
  attachFamilyCompanion: (
    familyId: string,
    payload: {
      kind: CompanionKind;
      path: string;
      name?: string;
      hf_repo?: string;
      variant_ids?: string[];
      set_as_default_mmproj?: boolean;
    },
  ) =>
    req<{ families: ModelFamily[]; companion: CompanionAsset }>(
      `/api/v1/families/${encodeURIComponent(familyId)}/companions`,
      { method: "POST", body: JSON.stringify(payload) },
    ),
  detachFamilyCompanion: (familyId: string, assetId: string) =>
    req<{ families: ModelFamily[]; deleted: boolean }>(
      `/api/v1/families/${encodeURIComponent(familyId)}/companions/${encodeURIComponent(assetId)}`,
      { method: "DELETE" },
    ),
  assignArtifactToFamily: (
    familyId: string,
    payload: { artifact_id: string; family_name?: string; hf_repo?: string; default_template_id?: string },
  ) =>
    req<{ families: ModelFamily[] }>(`/api/v1/families/${encodeURIComponent(familyId)}/assign`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getTemplates: async (): Promise<{ templates: ChatTemplateRecord[] }> => {
    const data = await req<ChatTemplateRecord[] | { templates: ChatTemplateRecord[] }>(
      "/api/v1/templates",
    );
    return Array.isArray(data) ? { templates: data } : data;
  },
  validateTemplate: (jinja_source: string) =>
    req<{ minja_ok: boolean; jinja2_ok: boolean; errors: string[]; warnings: string[] }>(
      "/api/v1/templates/validate",
      { method: "POST", body: JSON.stringify({ jinja_source }) },
    ),
  importTemplate: (body: {
    template_id?: string;
    family_id?: string | null;
    jinja_source?: string;
    local_path?: string;
    hf_repo?: string;
    filename?: string;
    strict?: boolean;
  }) =>
    req<ChatTemplateRecord>("/api/v1/templates", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deleteTemplate: (templateId: string) =>
    req<{ deleted: boolean; template_id: string }>(
      `/api/v1/templates/${encodeURIComponent(templateId)}`,
      { method: "DELETE" },
    ),

  getLoras: async (): Promise<{ loras: LoraRecord[] }> => {
    const data = await req<LoraRecord[] | { loras: LoraRecord[] }>("/api/v1/loras");
    return Array.isArray(data) ? { loras: data } : data;
  },
  getCompatibleLoras: async (
    artifactId: string,
    engineComponent: string,
  ): Promise<{ loras: LoraRecord[] }> => {
    const data = await req<LoraRecord[] | { loras: LoraRecord[] }>(
      `/api/v1/loras?artifact_id=${encodeURIComponent(artifactId)}&engine_component=${encodeURIComponent(engineComponent)}`,
    );
    return Array.isArray(data) ? { loras: data } : data;
  },
  importLora: (payload: { path: string; lora_id?: string; copy_into_workspace?: boolean }) =>
    req<LoraRecord>("/api/v1/loras", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteLora: (loraId: string) =>
    req<{ deleted: boolean; lora_id: string }>(
      `/api/v1/loras/${encodeURIComponent(loraId)}`,
      { method: "DELETE" },
    ),

  getHfTokenStatus: () => req<{ configured: boolean }>("/api/v1/hf/token/status"),
  setHfToken: (token: string) =>
    req<{ configured: boolean }>("/api/v1/hf/token", {
      method: "POST",
      body: JSON.stringify({ token }),
    }),
  searchHf: (q: string) =>
    req<{
      results: {
        repo_id: string;
        downloads?: number;
        likes?: number;
        gated?: boolean;
        tags?: string[];
      }[];
    }>(`/api/v1/hf/search?q=${encodeURIComponent(q)}`),
  getHfFiles: (owner: string, repo: string) =>
    req<{
      repo_id?: string;
      files: { path: string; size?: number; size_bytes?: number; sha256?: string | null }[];
    }>(`/api/v1/hf/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/files`),
  downloadHf: (
    repo_id: string,
    filename: string,
    opts?: { family_slug?: string; variant_slug?: string; expected_sha256?: string },
  ) =>
    req<DownloadJob>("/api/v1/downloads/hf", {
      method: "POST",
      body: JSON.stringify({ repo_id, filename, ...opts }),
    }),
  listDownloads: () => req<{ downloads: DownloadJob[] }>("/api/v1/downloads"),
  deleteDownload: (jobId: string) =>
    req<{ deleted: boolean; cancelled: boolean } & DownloadJob>(
      `/api/v1/downloads/${encodeURIComponent(jobId)}`,
      { method: "DELETE" },
    ),
  getEgressEvents: async (): Promise<{ events: AuditEvent[] }> => {
    const data = await req<{ events?: AuditEvent[]; audit?: AuditEvent[] }>("/api/v1/egress/events");
    return { events: data.events ?? data.audit ?? [] };
  },

  getUpdates: () => req<UpdatesPayload>("/api/v1/updates"),
  listEngines: () => req<EnginesListPayload>("/api/v1/engines"),
  installEngine: (engineId: string, existingBinary?: string | null) =>
    req<EngineInstallJob>(`/api/v1/engines/${encodeURIComponent(engineId)}/install`, {
      method: "POST",
      body: JSON.stringify({ existing_binary: existingBinary || null }),
    }),
  getEngineJob: (jobId: string) =>
    req<EngineInstallJob>(`/api/v1/engines/jobs/${encodeURIComponent(jobId)}`),
  listEngineJobs: async (): Promise<{
    jobs: {
      job_id?: string;
      id?: string;
      engine_id?: string;
      component?: string;
      status: string;
      progress?: number | null;
      message?: string | null;
      error?: string | null;
      created_at?: string;
      updated_at?: string;
      finished_at?: string | null;
    }[];
  }> => {
    const data = await req<
      | {
          job_id?: string;
          id?: string;
          engine_id?: string;
          component?: string;
          status: string;
          progress?: number | null;
          message?: string | null;
          error?: string | null;
          created_at?: string;
          updated_at?: string;
          finished_at?: string | null;
        }[]
      | {
          jobs?: {
            job_id?: string;
            id?: string;
            engine_id?: string;
            component?: string;
            status: string;
            progress?: number | null;
            message?: string | null;
            error?: string | null;
            created_at?: string;
            updated_at?: string;
            finished_at?: string | null;
          }[];
        }
    >("/api/v1/engines/jobs");
    return Array.isArray(data) ? { jobs: data } : { jobs: data.jobs ?? [] };
  },
  checkEngineCompatibility: (payload: {
    artifact_id: string;
    engine_ids?: string[];
    target_pools?: string[];
  }) =>
    req<{
      artifact_id: string;
      format: string;
      quant_scheme: string | null;
      results: CompatibilityResult[];
    }>("/api/v1/engines/compatibility", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  forkEngine: (
    engineId: string,
    payload: {
      new_variant: string;
      display_name?: string;
      description?: string;
      priority?: number;
      repo?: string;
    },
  ) =>
    req<{ id: string; path: string; engine: EngineSummary }>(
      `/api/v1/engines/${encodeURIComponent(engineId)}/fork`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  reloadEngines: () =>
    req<{ reloaded: boolean; count: number; engines: string[] }>("/api/v1/engines/reload", {
      method: "POST",
    }),
  runEngineDoctor: (component: string) =>
    req<{ component: string; ok: boolean; healthy?: boolean; summary: string; checks: (string | Record<string, unknown>)[]; remediation?: string | null }>(
      `/api/v1/engines/${encodeURIComponent(component)}/doctor`,
      { method: "POST" },
    ),
  assessUpdate: (
    component: string,
    payload: {
      candidate_version: string;
      source: string;
      binary_relpath: string;
      expected_sha256?: string | null;
      platform?: string;
      canary_config_id?: string | null;
    },
  ) =>
    req<{
      component: string;
      candidate_version: string;
      verdict: "pass" | "warn" | "fail";
      warnings: string[];
      errors: string[];
      report_json_path?: string | null;
      report_md_path?: string | null;
    }>(`/api/v1/updates/${encodeURIComponent(component)}/assess`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  promoteUpdate: (component: string, version: string) =>
    req<Record<string, unknown>>(`/api/v1/updates/${encodeURIComponent(component)}/promote`, {
      method: "POST",
      body: JSON.stringify({ version }),
    }),
  rollbackUpdate: (component: string) =>
    req<Record<string, unknown>>(`/api/v1/updates/${encodeURIComponent(component)}/rollback`, {
      method: "POST",
    }),

  getMatrix: () => req<{ rows: MatrixRow[]; count: number }>("/api/v1/matrix?format=json"),
  getMatrixTsv: async () => {
    const res = await fetch("/api/v1/matrix?format=tsv", { headers: authHeaders() });
    if (res.status === 401) authRequiredListeners.forEach((fn) => fn());
    if (!res.ok) throw new Error("Failed to export TSV");
    return res.text();
  },
  getMatrixCsv: async () => {
    const res = await fetch("/api/v1/matrix?format=csv", { headers: authHeaders() });
    if (res.status === 401) authRequiredListeners.forEach((fn) => fn());
    if (!res.ok) throw new Error("Failed to export CSV");
    return res.text();
  },
  importMatrix: (content: string, format: "csv" | "tsv" | "jsonl") =>
    req<{ rows: MatrixRow[]; count: number }>("/api/v1/matrix/import", {
      method: "POST",
      body: JSON.stringify({ content, format }),
    }),
  buildRecipeFromRow: (row: MatrixRow) =>
    req<ChassisRecipe>("/api/v1/matrix/recipe", {
      method: "POST",
      body: JSON.stringify(row),
    }),
  startBenchmarkRun: (
    config_id: string,
    profile_name = "quick",
    mode = "target_ctx",
    speed_floor_tps?: number | null,
  ) =>
    req<{ run_id: string; status: string }>("/api/v1/benchmarks/runs", {
      method: "POST",
      body: JSON.stringify({
        config_id,
        profile_name,
        mode,
        ...(speed_floor_tps != null ? { speed_floor_tps } : {}),
      }),
    }),
  getBenchmarkRuns: (limit = 20) =>
    req<
      {
        run_id: string;
        status: string;
        mode: string;
        profile_name: string;
        config_id: string | null;
        created_at: string;
        updated_at: string;
      }[]
    >(`/api/v1/benchmarks/runs?limit=${limit}`),
  getBenchmarkRun: (runId: string) =>
    req<{ run: Record<string, unknown>; trials: Record<string, unknown>[] }>(
      `/api/v1/benchmarks/runs/${encodeURIComponent(runId)}`,
    ),
  cancelBenchmarkRun: (runId: string) =>
    req<{ run_id: string; cancel_requested: boolean }>(
      `/api/v1/benchmarks/runs/${encodeURIComponent(runId)}/cancel`,
      { method: "POST" },
    ),
  simulateMemory: (payload: {
    artifact_id: string;
    gpu_pools: string[];
    n_ctx: number;
    parallel: number;
    kv_quant_k: string;
    kv_quant_v: string;
    offload_strategy: "vram_only" | "moe_ram_offload" | "tiered_ssd_offload";
    engine_component?: string;
  }) =>
    req<MemorySimulation>("/api/v1/memory/simulate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  activatePowerProfile: (profileId: string) =>
    req<{ active_power_profile: string; applied: unknown[] }>(
      `/api/v1/power/profiles/${encodeURIComponent(profileId)}/activate`,
      { method: "POST" },
    ),

  getPlugins: () => req<{ plugins: PluginDescriptor[] }>("/api/v1/plugins"),
  installPlugin: (manifest: Record<string, unknown>) =>
    req<{ plugin: PluginDescriptor; token: string }>("/api/v1/plugins", {
      method: "POST",
      body: JSON.stringify(manifest),
    }),
  uninstallPlugin: (pluginId: string) =>
    req<{ deleted: boolean; plugin_id: string }>(
      `/api/v1/plugins/${encodeURIComponent(pluginId)}`,
      { method: "DELETE" },
    ),

  getLeases: () => req<{ leases: Record<string, unknown>[] }>("/api/v1/leases"),
  acquireLease: (payload: {
    mode?: "router_exclusive" | "ephemeral_worker";
    target_config_id: string;
    ttl_seconds?: number;
    restrict_router_auth?: boolean;
    power_limits_w?: Record<string, number> | null;
  }) =>
    req<Record<string, unknown>>("/api/v1/leases", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  renewLease: (leaseId: string, extend_seconds = 300) =>
    req<Record<string, unknown>>(`/api/v1/leases/${encodeURIComponent(leaseId)}/renew`, {
      method: "POST",
      body: JSON.stringify({ extend_seconds }),
    }),
  releaseLease: (leaseId: string) =>
    req<{ released: boolean; lease_id: string }>(
      `/api/v1/leases/${encodeURIComponent(leaseId)}`,
      { method: "DELETE" },
    ),

  getProvenance: (targetId: string) =>
    req<Record<string, unknown>>(`/api/v1/provenance/${encodeURIComponent(targetId)}`),
};
