import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { setRouterPendingStaged, type RouterStreamState } from "../api/useTelemetryStream";
import type {
  AuditEvent,
  EngineSummary,
  HardwareProfile,
  LoraRecord,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  PluginDescriptor,
  RolesConfig,
  RouterStatus,
  RunConfig,
  SettingsConfig,
  SystemStatus,
  ThemeId,
  UpdatesPayload,
  ChatTemplateRecord,
} from "../types/chassis";

export const DEFAULT_SETTINGS: SettingsConfig = {
  schema_version: 1,
  daemon_host: "127.0.0.1",
  daemon_port: 8420,
  router_host: "127.0.0.1",
  router_port: 8080,
  lan_enabled: false,
  allowed_lan_hosts: [],
  tailscale_enabled: false,
  tailscale_hostname: null,
  display_gpu_headroom_mib: 1024,
  headless_gpu_headroom_mib: 256,
  host_ram_reserve_mib: 4096,
  external_model_roots: [],
  egress_allowlist: [],
  power_enabled: false,
  power_psu_cap_w: null,
  power_profiles: [
    { id: "silent", label: "Silent", limits_w: {} },
    { id: "balanced", label: "Balanced", limits_w: {} },
    { id: "max_perf", label: "Max Perf", limits_w: {} },
  ],
  active_power_profile: null,
  sandbox_default: "direct",
  ui_theme: "dark",
  temp_warn_c: 65,
  temp_crit_c: 80,
  vram_drift_threshold_pct: 10,
};

export const VALID_THEMES: ThemeId[] = ["dark", "light", "catppuccin", "tokyo-night", "nord"];

export interface ChassisData {
  hardware: HardwareProfile | null;
  setHardware: React.Dispatch<React.SetStateAction<HardwareProfile | null>>;
  settings: SettingsConfig;
  setSettings: React.Dispatch<React.SetStateAction<SettingsConfig>>;
  systemStatus: SystemStatus | null;
  setSystemStatus: React.Dispatch<React.SetStateAction<SystemStatus | null>>;
  configs: RunConfig[];
  setConfigs: React.Dispatch<React.SetStateAction<RunConfig[]>>;
  roles: RolesConfig | null;
  setRoles: React.Dispatch<React.SetStateAction<RolesConfig | null>>;
  routerStatus: RouterStatus | null;
  setRouterStatus: React.Dispatch<React.SetStateAction<RouterStatus | null>>;
  artifacts: ModelArtifact[];
  setArtifacts: React.Dispatch<React.SetStateAction<ModelArtifact[]>>;
  families: ModelFamily[];
  setFamilies: React.Dispatch<React.SetStateAction<ModelFamily[]>>;
  templates: ChatTemplateRecord[];
  setTemplates: React.Dispatch<React.SetStateAction<ChatTemplateRecord[]>>;
  loras: LoraRecord[];
  setLoras: React.Dispatch<React.SetStateAction<LoraRecord[]>>;
  updates: UpdatesPayload | null;
  setUpdates: React.Dispatch<React.SetStateAction<UpdatesPayload | null>>;
  engines: EngineSummary[];
  setEngines: React.Dispatch<React.SetStateAction<EngineSummary[]>>;
  matrixRows: MatrixRow[];
  setMatrixRows: React.Dispatch<React.SetStateAction<MatrixRow[]>>;
  communityRows: MatrixRow[];
  setCommunityRows: React.Dispatch<React.SetStateAction<MatrixRow[]>>;
  egressEvents: AuditEvent[];
  setEgressEvents: React.Dispatch<React.SetStateAction<AuditEvent[]>>;
  plugins: PluginDescriptor[];
  setPlugins: React.Dispatch<React.SetStateAction<PluginDescriptor[]>>;
  theme: ThemeId;
  setTheme: React.Dispatch<React.SetStateAction<ThemeId>>;
  launchingConfigIds: string[];
  setLaunchingConfigIds: React.Dispatch<React.SetStateAction<string[]>>;
  launchingConfigsRef: React.MutableRefObject<Set<string>>;
  loadAll: () => Promise<void>;
  refreshRouterStatus: () => Promise<void>;
  mergedRouterStatus: RouterStatus | null;
  runningCount: number;
}

export function useChassisData(stream: RouterStreamState): ChassisData {
  const [theme, setTheme] = useState<ThemeId>("dark");
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [settings, setSettings] = useState<SettingsConfig>(DEFAULT_SETTINGS);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [configs, setConfigs] = useState<RunConfig[]>([]);
  const [roles, setRoles] = useState<RolesConfig | null>(null);
  const [routerStatus, setRouterStatus] = useState<RouterStatus | null>(null);
  const [artifacts, setArtifacts] = useState<ModelArtifact[]>([]);
  const [families, setFamilies] = useState<ModelFamily[]>([]);
  const [templates, setTemplates] = useState<ChatTemplateRecord[]>([]);
  const [loras, setLoras] = useState<LoraRecord[]>([]);
  const [updates, setUpdates] = useState<UpdatesPayload | null>(null);
  const [engines, setEngines] = useState<EngineSummary[]>([]);
  const [matrixRows, setMatrixRows] = useState<MatrixRow[]>([]);
  const [communityRows, setCommunityRows] = useState<MatrixRow[]>([]);
  const [egressEvents, setEgressEvents] = useState<AuditEvent[]>([]);
  const [plugins, setPlugins] = useState<PluginDescriptor[]>([]);
  const [launchingConfigIds, setLaunchingConfigIds] = useState<string[]>([]);
  const launchingConfigsRef = useRef<Set<string>>(new Set());

  const loadAll = useCallback(async () => {
    const results = await Promise.allSettled([
      api.getHardware(),
      api.getSettings(),
      api.getSystemStatus(),
      api.getConfigs(),
      api.getRoles(),
      api.getRouterStatus(),
      api.getArtifacts(),
      api.getFamilies(),
      api.getTemplates(),
      api.getLoras(),
      api.getUpdates(),
      api.listEngines(),
      api.getMatrix(),
      api.getEgressEvents(),
      api.getPlugins(),
    ]);

    if (results[0].status === "fulfilled") setHardware(results[0].value);
    if (results[1].status === "fulfilled") {
      setSettings(results[1].value);
      const t = results[1].value.ui_theme as ThemeId;
      if (VALID_THEMES.includes(t)) {
        setTheme(t);
      }
    }
    if (results[2].status === "fulfilled") setSystemStatus(results[2].value);
    if (results[3].status === "fulfilled") setConfigs(results[3].value);
    if (results[4].status === "fulfilled") setRoles(results[4].value);
    if (results[5].status === "fulfilled") setRouterStatus(results[5].value);
    if (results[6].status === "fulfilled") setArtifacts(results[6].value.artifacts ?? []);
    if (results[7].status === "fulfilled") setFamilies(results[7].value.families ?? []);
    if (results[8].status === "fulfilled") setTemplates(results[8].value.templates ?? []);
    if (results[9].status === "fulfilled") setLoras(results[9].value.loras ?? []);
    if (results[10].status === "fulfilled") setUpdates(results[10].value);
    if (results[11].status === "fulfilled") setEngines(results[11].value.engines ?? []);
    if (results[12].status === "fulfilled") setMatrixRows(results[12].value.rows ?? []);
    if (results[13].status === "fulfilled") setEgressEvents(results[13].value.events ?? []);
    if (results[14].status === "fulfilled") setPlugins(results[14].value.plugins ?? []);
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const refreshRouterStatus = useCallback(async () => {
    const rs = await api.getRouterStatus().catch(() => null);
    if (rs) {
      setRouterPendingStaged(rs.pending_staged);
      setRouterStatus(rs);
    }
  }, []);

  useEffect(() => {
    if (stream.pendingStaged === false && routerStatus?.pending_staged) {
      setRouterStatus({ ...routerStatus, pending_staged: false });
    }
  }, [stream.pendingStaged, routerStatus]);

  // WS reconciliation: overlay stream live state / pending_staged onto the
  // polled routerStatus, and mark in-flight launches as "loading".
  const baseLive = stream.routerLive ?? routerStatus?.live ?? null;
  const mergedModelStates: Record<string, string> = { ...(baseLive?.model_states ?? {}) };
  for (const sid of launchingConfigIds) {
    const cur = mergedModelStates[sid];
    if (cur !== "ready" && cur !== "running") {
      mergedModelStates[sid] = "loading";
    }
  }
  const mergedRouterStatus: RouterStatus | null = routerStatus
    ? {
        ...routerStatus,
        live: baseLive
          ? { ...baseLive, model_states: mergedModelStates }
          : routerStatus.live,
        pending_staged: Boolean(routerStatus.pending_staged || stream.pendingStaged),
      }
    : null;

  const runningCount = Object.values(mergedRouterStatus?.live.model_states ?? {}).filter(
    (st) => st === "ready" || st === "running",
  ).length;

  return {
    hardware,
    setHardware,
    settings,
    setSettings,
    systemStatus,
    setSystemStatus,
    configs,
    setConfigs,
    roles,
    setRoles,
    routerStatus,
    setRouterStatus,
    artifacts,
    setArtifacts,
    families,
    setFamilies,
    templates,
    setTemplates,
    loras,
    setLoras,
    updates,
    setUpdates,
    engines,
    setEngines,
    matrixRows,
    setMatrixRows,
    communityRows,
    setCommunityRows,
    egressEvents,
    setEgressEvents,
    plugins,
    setPlugins,
    theme,
    setTheme,
    launchingConfigIds,
    setLaunchingConfigIds,
    launchingConfigsRef,
    loadAll,
    refreshRouterStatus,
    mergedRouterStatus,
    runningCount,
  };
}
