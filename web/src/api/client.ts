import type {
  AuditEvent,
  ChatTemplateRecord,
  CompanionAsset,
  CompanionKind,
  DiscoveredMediaFile,
  HardwareProfile,
  LoraRecord,
  MatrixRow,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  PluginDescriptor,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  SlotConfig,
  SystemStatus,
  UpdatesPayload,
} from "../types/chassis";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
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
    req<{ hardware: HardwareProfile; drifted: boolean; affected_slots: string[] }>(
      "/api/v1/hardware/rescan",
      { method: "POST" },
    ),
  getSettings: () => req<SettingsConfig>("/api/v1/settings"),
  saveSettings: (s: SettingsConfig) =>
    req<SettingsConfig>("/api/v1/settings", { method: "PUT", body: JSON.stringify(s) }),
  getSystemStatus: () => req<SystemStatus>("/api/v1/system/status"),
  getAuditEvents: (category?: string, limit = 80) =>
    req<{ events: AuditEvent[] }>(
      `/api/v1/audit?limit=${limit}${category ? `&category=${encodeURIComponent(category)}` : ""}`,
    ),

  getSlots: () => req<SlotConfig[]>("/api/v1/slots"),
  createSlot: (slot: SlotConfig) =>
    req<SlotConfig>("/api/v1/slots", { method: "POST", body: JSON.stringify(slot) }),
  updateSlot: (slotId: string, slot: SlotConfig) =>
    req<SlotConfig>(`/api/v1/slots/${encodeURIComponent(slotId)}`, {
      method: "PUT",
      body: JSON.stringify(slot),
    }),
  deleteSlot: (slotId: string) =>
    req<{ deleted: boolean }>(`/api/v1/slots/${encodeURIComponent(slotId)}`, {
      method: "DELETE",
    }),

  getRoles: () => req<RolesConfig>("/api/v1/roles"),
  updateRoles: (roles: RolesConfig) =>
    req<RolesConfig>("/api/v1/roles", { method: "PUT", body: JSON.stringify(roles) }),
  activateMode: (modeId: string) =>
    req<{ active_mode: string; live_switched: boolean; recompiled: boolean }>(
      `/api/v1/modes/${encodeURIComponent(modeId)}/activate`,
      { method: "POST" },
    ),

  getRouterStatus: () => req<RouterStatus>("/api/v1/router/status"),
  applyRouterConfig: (force = false) =>
    req<{ status: string; validated: boolean; warnings: string[]; pending_staged: boolean }>(
      "/api/v1/router/apply",
      { method: "POST", body: JSON.stringify({ force }) },
    ),
  pauseRouter: (slotId?: string) =>
    req<{ paused: string[] }>("/api/v1/router/pause", {
      method: "POST",
      body: JSON.stringify({ slot_id: slotId ?? null }),
    }),
  resumeRouter: (slotId?: string) =>
    req<{ resumed: string[] }>("/api/v1/router/resume", {
      method: "POST",
      body: JSON.stringify({ slot_id: slotId ?? null }),
    }),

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
  getFamilies: () => req<{ families: ModelFamily[] }>("/api/v1/families"),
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

  getTemplates: () => req<{ templates: ChatTemplateRecord[] }>("/api/v1/templates"),
  getLoras: () => req<{ loras: LoraRecord[] }>("/api/v1/loras"),

  getHfTokenStatus: () => req<{ configured: boolean }>("/api/v1/hf/token/status"),
  setHfToken: (token: string) =>
    req<{ configured: boolean }>("/api/v1/hf/token", {
      method: "POST",
      body: JSON.stringify({ token }),
    }),
  searchHf: (q: string) =>
    req<{ results: { id: string; downloads?: number; likes?: number }[] }>(
      `/api/v1/hf/search?q=${encodeURIComponent(q)}`,
    ),
  getHfFiles: (owner: string, repo: string) =>
    req<{ files: { path: string; size?: number }[] }>(
      `/api/v1/hf/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/files`,
    ),
  downloadHf: (repo_id: string, filename: string) =>
    req<{ status: string; path?: string }>("/api/v1/downloads/hf", {
      method: "POST",
      body: JSON.stringify({ repo_id, filename }),
    }),
  getEgressEvents: () => req<{ events: AuditEvent[] }>("/api/v1/egress/events"),

  getUpdates: () => req<UpdatesPayload>("/api/v1/updates"),
  runEngineDoctor: (component: string) =>
    req<{ component: string; ok: boolean; summary: string; checks: string[]; remediation?: string | null }>(
      `/api/v1/updates/${encodeURIComponent(component)}/doctor`,
      { method: "POST" },
    ),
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
    const res = await fetch("/api/v1/matrix?format=tsv");
    if (!res.ok) throw new Error("Failed to export TSV");
    return res.text();
  },
  getMatrixCsv: async () => {
    const res = await fetch("/api/v1/matrix?format=csv");
    if (!res.ok) throw new Error("Failed to export CSV");
    return res.text();
  },
  importMatrix: (content: string, format: "csv" | "tsv" | "jsonl") =>
    req<{ rows: MatrixRow[]; count: number }>("/api/v1/matrix/import", {
      method: "POST",
      body: JSON.stringify({ content, format }),
    }),
  startBenchmarkRun: (slot_id: string, profile_name = "quick", mode = "target_ctx") =>
    req<{ run_id: string; status: string }>("/api/v1/benchmarks/runs", {
      method: "POST",
      body: JSON.stringify({ slot_id, profile_name, mode }),
    }),
  simulateMemory: (payload: {
    artifact_id: string;
    gpu_pools: string[];
    n_ctx: number;
    parallel: number;
    kv_quant_k: string;
    kv_quant_v: string;
    offload_strategy: "vram_only" | "moe_ram_offload" | "tiered_ssd_offload";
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
};
