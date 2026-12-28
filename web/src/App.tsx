import { useCallback, useEffect, useState } from "react";
import { api, onAuthRequired, setAdminToken } from "./api/client";
import { useTelemetryStream } from "./api/useTelemetryStream";
import { CommandPalette } from "./components/CommandPalette";
import { Header } from "./components/Header";
import { QuickConnectModal } from "./components/QuickConnectModal";
import { ServingDrawer } from "./components/ServingDrawer";
import { Sidebar } from "./components/Sidebar";
import { SlotInspector } from "./components/SlotInspector";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { EnginesPage } from "./pages/EnginesPage";
import { LaunchpadPage } from "./pages/LaunchpadPage";
import { ModelsPage } from "./pages/ModelsPage";
import { PluginHostPage } from "./pages/PluginHostPage";
import { RigPage } from "./pages/RigPage";
import { SettingsPage } from "./pages/SettingsPage";
import type {
  AuditEvent,
  ChassisRecipe,
  ChatTemplateRecord,
  CoreTab,
  EngineSummary,
  HardwareProfile,
  LoraRecord,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  PluginDescriptor,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  SlotConfig,
  SystemStatus,
  ThemeId,
  UpdatesPayload,
} from "./types/chassis";
import {
  compatibleEnginesForFormat,
  defaultKvQuantForEngine,
  hfExtensionsFromEngines,
} from "./utils/format";

const DEFAULT_SETTINGS: SettingsConfig = {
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
  role_definitions: [
    { id: "chatting", label: "Chatting", color: "#38bdf8", api_exposed: true, desc: "Everyday conversation & Q&A" },
    { id: "coding", label: "Coding", color: "#60a5fa", api_exposed: true, desc: "Code generation & harnesses" },
    { id: "research", label: "Research", color: "#f472b6", api_exposed: true, desc: "Deep synthesis & document reading" },
    { id: "creative", label: "Creative", color: "#f59e0b", api_exposed: true, desc: "Long-form prose & editing" },
    { id: "planning", label: "Planning", color: "#a78bfa", api_exposed: true, desc: "Deep reasoning & architecture" },
    { id: "fast", label: "Fast", color: "#2dd4bf", api_exposed: true, desc: "Low-latency utility & routing" },
    { id: "experimental", label: "Experimental", color: "#94a3b8", api_exposed: false, desc: "A/B sandbox configs" },
  ],
  vram_drift_threshold_pct: 10,
};

export function App() {
  const [authRevision, setAuthRevision] = useState(0);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authTokenInput, setAuthTokenInput] = useState("");
  const stream = useTelemetryStream(authRevision);

  const [activeTab, setActiveTab] = useState<CoreTab>("launchpad");
  const [theme, setTheme] = useState<ThemeId>("dark");
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [settings, setSettings] = useState<SettingsConfig>(DEFAULT_SETTINGS);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [slots, setSlots] = useState<SlotConfig[]>([]);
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

  // Drill-down & filter state
  const [selectedFamilyId, setSelectedFamilyId] = useState<string | null>(null);
  const [selectedVariantId, setSelectedVariantId] = useState<string | null>(null);
  const [modelsEngineFilter, setModelsEngineFilter] = useState<string>("all");
  const [selectedEngineId, setSelectedEngineId] = useState<string | null>(null);
  const [benchEngineFilter, setBenchEngineFilter] = useState<string>("all");
  const [benchFamilyFilter, setBenchFamilyFilter] = useState<string>("all");

  // Drawers & modals
  const [inspectorSlotId, setInspectorSlotId] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"overview" | "modify" | "test" | "connect">("overview");
  const [navCollapsed, setNavCollapsed] = useState(false);
  const [servingOpen, setServingOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1100 : true,
  );
  const [connectOpen, setConnectOpen] = useState(false);
  const [cmdkOpen, setCmdkOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = window.setTimeout(() => setToastMsg(null), 2800);
    return () => window.clearTimeout(t);
  }, [toastMsg]);

  const loadAll = useCallback(async () => {
    const results = await Promise.allSettled([
      api.getHardware(),
      api.getSettings(),
      api.getSystemStatus(),
      api.getSlots(),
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
      if (["dark", "light", "catppuccin", "tokyo-night", "nord"].includes(t)) {
        setTheme(t);
      }
    }
    if (results[2].status === "fulfilled") setSystemStatus(results[2].value);
    if (results[3].status === "fulfilled") setSlots(results[3].value);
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
    return onAuthRequired(() => {
      setAuthModalOpen(true);
    });
  }, []);

  const handleSubmitAdminToken = async () => {
    const trimmed = authTokenInput.trim();
    if (!trimmed) return;
    setAdminToken(trimmed);
    setAuthTokenInput("");
    setAuthModalOpen(false);
    setAuthRevision((r) => r + 1);
    await loadAll();
  };

  // Apply theme to document root
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Global keyboard shortcuts (Cmd/Ctrl+K, Escape)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdkOpen((o) => !o);
      } else if (e.key === "Escape") {
        setCmdkOpen(false);
        setInspectorSlotId(null);
        setConnectOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const mergedRouterStatus: RouterStatus | null = routerStatus
    ? {
        ...routerStatus,
        live: stream.routerLive ?? routerStatus.live,
        pending_staged: stream.pendingStaged ?? routerStatus.pending_staged,
      }
    : null;

  const runningCount = Object.values(mergedRouterStatus?.live.model_states ?? {}).filter(
    (st) => st === "ready" || st === "running" || st === "starting",
  ).length;

  const handleSaveSettings = async (next: SettingsConfig) => {
    const saved = await api.saveSettings(next);
    setSettings(saved);
    if (["dark", "light", "catppuccin", "tokyo-night", "nord"].includes(saved.ui_theme)) {
      setTheme(saved.ui_theme as ThemeId);
    }
  };

  const handleThemeChange = (nextTheme: ThemeId) => {
    setTheme(nextTheme);
    const updated = { ...settings, ui_theme: nextTheme };
    setSettings(updated);
    api.saveSettings(updated).catch(() => {});
  };

  const handleSaveSlot = async (updated: SlotConfig) => {
    const saved = await api.updateSlot(updated.slot_id, updated);
    setSlots((prev) => prev.map((s) => (s.slot_id === saved.slot_id ? saved : s)));
    await api.applyRouterConfig(false).catch(() => {});
    const rs = await api.getRouterStatus().catch(() => null);
    if (rs) setRouterStatus(rs);
  };

  const handleToggleStar = async (slot: SlotConfig) => {
    const updated = { ...slot, starred: !slot.starred };
    setSlots((prev) => prev.map((s) => (s.slot_id === slot.slot_id ? updated : s)));
    try {
      await api.updateSlot(slot.slot_id, updated);
    } catch {
      await loadAll();
    }
  };

  const handleDuplicateSlot = async (slot: SlotConfig) => {
    const suffix = Math.floor(Math.random() * 90 + 10);
    const copy: SlotConfig = {
      ...structuredClone(slot),
      slot_id: `${slot.slot_id}-copy-${suffix}`,
      display_name: `${slot.display_name || slot.slot_id} (Copy)`,
      starred: false,
      status: "uncalibrated",
    };
    try {
      const created = await api.createSlot(copy);
      setSlots((prev) => [...prev, created]);
      setInspectorSlotId(created.slot_id);
      setInspectorTab("modify");
      showToast(`Duplicated ${slot.display_name || slot.slot_id}`);
    } catch (err) {
      showToast(`Duplicate failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDeleteSlot = async (slotId: string) => {
    try {
      await api.deleteSlot(slotId);
      setSlots((prev) => prev.filter((s) => s.slot_id !== slotId));
      setInspectorSlotId(null);
      showToast(`Deleted ${slotId}`);
    } catch (err) {
      showToast(`Delete failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCreateConfigForVariant = async (family: ModelFamily, variant: ModelArtifact) => {
    const hwCompatIds = compatibleEnginesForFormat(variant.format, engines, {
      requireHardwareMatch: true,
    });
    const compatEngineIds =
      hwCompatIds.length > 0 ? hwCompatIds : compatibleEnginesForFormat(variant.format, engines);
    const chosenEngineId = compatEngineIds[0] ?? engines[0]?.id ?? "llama.cpp:baseline";
    const chosenEngine = engines.find((e) => e.id === chosenEngineId);
    const defaultKv = defaultKvQuantForEngine(chosenEngine);
    const gpu0 = hardware?.gpus[0];
    const slug = `${family.family_id}-${variant.quant || variant.format}`
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, "-")
      .slice(0, 64);
    const suffix = Math.floor(Math.random() * 90 + 10);
    const newSlot: SlotConfig = {
      schema_version: 1,
      slot_id: `${slug}-${suffix}`,
      display_name: `${family.name} · ${variant.quant || variant.format.toUpperCase()}`,
      enabled: true,
      starred: false,
      role_id: settings.role_definitions[0]?.id ?? null,
      reasoning_mode: "off",
      sampler: {
        temperature: 0.6,
        top_p: 0.95,
        top_k: null,
        min_p: null,
        repeat_penalty: null,
        presence_penalty: null,
        frequency_penalty: null,
        seed: null,
      },
      status: "uncalibrated",
      artifact_id: variant.artifact_id,
      engine_component: chosenEngineId,
      protocols: ["openai"],
      sandbox_profile: settings.sandbox_default,
      scheduling: { evict_cost: 10, ttl_seconds: 900, preload: false },
      placement: {
        gpus: gpu0
          ? [{ pool: gpu0.pool, pci_bus_id: gpu0.pci_bus_id, gpu_uuid: gpu0.gpu_uuid }]
          : [],
        offload_strategy: "vram_only",
        calibration_margin_pct: 12,
        observed_peak_mib: {},
        calibrated_capacities_mib: {},
      },
      runtime: {
        n_ctx: 32768,
        parallel: 1,
        kv_quant: { k: defaultKv, v: defaultKv },
        chat_template_id: family.default_template_id,
        enable_vision: true,
        mmproj_path: null,
        quality_shortcuts: [],
        strip_params: [],
        loaded_loras: [],
        extra_args: [],
        engine_config_overrides: {},
        extra_env: {},
      },
      drift_reasons: [],
      tight_headroom_warning: false,
    };

    try {
      const created = await api.createSlot(newSlot);
      setSlots((prev) => [...prev, created]);
      setInspectorSlotId(created.slot_id);
      setInspectorTab("modify");
      showToast(`Created Launch Config ${created.display_name}`);
    } catch (err) {
      showToast(`Create failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleApplyRecipeAsSlot = async (
    recipe: ChassisRecipe,
    variant: ModelArtifact,
    family?: ModelFamily,
  ) => {
    const gpu0 = hardware?.gpus[0];
    const baseName = (family?.name ?? variant.name)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    const suffix = Math.random().toString(36).slice(2, 6);
    const slotId = `${baseName || "model"}-recipe-${suffix}`;
    const offloadRaw = recipe.offload_strategy;
    const offload: SlotConfig["placement"]["offload_strategy"] =
      offloadRaw === "moe_ram_offload" || offloadRaw === "tiered_ssd_offload"
        ? offloadRaw
        : "vram_only";
    const newSlot: SlotConfig = {
      schema_version: 1,
      slot_id: slotId,
      display_name: `${family?.name ?? variant.name} (${recipe.n_ctx >= 1024 ? `${Math.round(recipe.n_ctx / 1024)}K` : recipe.n_ctx} recipe)`,
      enabled: true,
      starred: false,
      role_id: null,
      reasoning_mode: "medium",
      sampler: {
        temperature: null,
        top_p: null,
        top_k: null,
        min_p: null,
        repeat_penalty: null,
        presence_penalty: null,
        frequency_penalty: null,
        seed: null,
      },
      status: "uncalibrated",
      artifact_id: variant.artifact_id,
      engine_component: recipe.engine_component || "llama.cpp:baseline",
      protocols: ["openai"],
      sandbox_profile: settings.sandbox_default,
      scheduling: { evict_cost: 50, ttl_seconds: 600, preload: false },
      placement: {
        gpus: gpu0
          ? [{ pool: gpu0.pool, pci_bus_id: gpu0.pci_bus_id, gpu_uuid: gpu0.gpu_uuid }]
          : [],
        offload_strategy: offload,
        calibration_margin_pct: 5,
        observed_peak_mib: {},
        calibrated_capacities_mib: {},
      },
      runtime: {
        n_ctx: recipe.n_ctx || 8192,
        parallel: recipe.parallel || 1,
        kv_quant: {
          k: recipe.kv_quant?.k || "q8_0",
          v: recipe.kv_quant?.v || "q8_0",
        },
        chat_template_id: family?.default_template_id ?? null,
        enable_vision: true,
        mmproj_path: null,
        quality_shortcuts: recipe.quality_shortcuts ?? [],
        strip_params: [],
        loaded_loras: [],
        extra_args: recipe.extra_args ?? [],
        engine_config_overrides: {},
        extra_env: {},
      },
      drift_reasons: [],
      tight_headroom_warning: false,
    };
    const created = await api.createSlot(newSlot);
    setSlots((prev) => [...prev, created]);
    setInspectorSlotId(created.slot_id);
    setInspectorTab("modify");
    showToast(`Applied benchmark recipe as slot ${created.slot_id}`);
  };

  const handlePinToRole = async (roleId: string, slotId: string) => {
    const baseRoles: RolesConfig = roles ?? {
      schema_version: 1,
      active_mode: "daily_driver",
      modes: {
        daily_driver: {
          label: "Daily Driver",
          power_profile: null,
          disable_ttl_eviction: false,
          roles: {},
        },
      },
    };
    const modeId = baseRoles.active_mode;
    const mode = baseRoles.modes[modeId] ?? {
      label: modeId,
      power_profile: null,
      disable_ttl_eviction: false,
      roles: {},
    };
    const next: RolesConfig = {
      ...baseRoles,
      modes: {
        ...baseRoles.modes,
        [modeId]: { ...mode, roles: { ...mode.roles, [roleId]: slotId } },
      },
    };
    const saved = await api.updateRoles(next);
    setRoles(saved);
    await api.applyRouterConfig(false).catch(() => {});
    showToast(`Pinned ${slotId} as active ${roleId}`);
  };

  const handleActivateMode = async (modeId: string) => {
    try {
      await api.activateMode(modeId);
      setRoles((prev) => (prev ? { ...prev, active_mode: modeId } : prev));
      showToast(`Switched Rig Mode to ${roles?.modes[modeId]?.label ?? modeId}`);
    } catch (err) {
      showToast(`Mode switch failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleToggleLaunch = async (slot: SlotConfig, currentlyLoaded: boolean) => {
    try {
      if (currentlyLoaded) {
        await api.pauseRouter(slot.slot_id);
        showToast(`Paused ${slot.display_name || slot.slot_id}`);
      } else {
        await api.resumeRouter(slot.slot_id).catch(() => {});
        await api.applyRouterConfig(false).catch(() => {});
        // Warm-load request via daemon-authenticated proxy endpoint
        api.warmSlot(slot.slot_id).catch(() => {});
        showToast(`Ready to serve ${slot.display_name || slot.slot_id} on :${settings.router_port}`);
      }
      const rs = await api.getRouterStatus().catch(() => null);
      if (rs) setRouterStatus(rs);
    } catch (err) {
      showToast(`Router action failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRescanHardware = async () => {
    try {
      const res = await api.rescanHardware();
      setHardware(res.hardware);
      await loadAll();
      const affectedCount = Array.isArray(res.affected_slots)
        ? res.affected_slots.length
        : Object.keys(res.affected_slots ?? {}).length;
      showToast(
        res.drifted
          ? `Hardware drift detected (${affectedCount} slot(s) flagged)`
          : "Hardware rescanned — no drift",
      );
    } catch (err) {
      showToast(`Rescan failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleActivatePowerProfile = async (profileId: string) => {
    try {
      await api.activatePowerProfile(profileId);
      setSettings((prev) => ({ ...prev, active_power_profile: profileId }));
      showToast(`Activated power profile: ${profileId}`);
    } catch (err) {
      showToast(`Power switch failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const inspectedSlot = slots.find((s) => s.slot_id === inspectorSlotId) ?? null;
  const inspectedArtifact = inspectedSlot
    ? artifacts.find((a) => a.artifact_id === inspectedSlot.artifact_id)
    : undefined;
  const inspectedFamily = inspectedSlot
    ? families.find((f) => f.variants.some((v) => v.artifact_id === inspectedSlot.artifact_id))
    : undefined;
  const inspectedLoaded = inspectedSlot
    ? ["ready", "running", "starting"].includes(
        mergedRouterStatus?.live.model_states[inspectedSlot.slot_id] ?? "",
      )
    : false;

  const activePlugin = activeTab.startsWith("plugin:")
    ? plugins.find((p) => p.id === activeTab.slice("plugin:".length)) ?? null
    : null;

  return (
    <div className="h-screen overflow-hidden flex flex-col text-sm">
      <Header
        hardware={hardware}
        liveGpus={stream.gpus}
        liveHost={stream.host}
        settings={settings}
        routerStatus={mergedRouterStatus}
        runningCount={runningCount}
        pendingStaged={Boolean(mergedRouterStatus?.pending_staged)}
        rightOpen={servingOpen}
        onOpenCommandPalette={() => setCmdkOpen(true)}
        onRefresh={() => {
          void loadAll();
          showToast("Refreshed state");
        }}
        onToggleServing={() => setServingOpen((o) => !o)}
        onResumeRouter={async () => {
          await api.resumeRouter().catch(() => {});
          showToast("Router resumed");
          const rs = await api.getRouterStatus().catch(() => null);
          if (rs) setRouterStatus(rs);
        }}
        onNavigate={(tab) => setActiveTab(tab)}
      />

      <div className="flex-1 flex flex-col md:flex-row min-h-0 min-w-0">
        <Sidebar
          activeTab={activeTab}
          plugins={plugins}
          theme={theme}
          runningCount={runningCount}
          collapsed={navCollapsed}
          onToggleCollapse={() => setNavCollapsed((c) => !c)}
          onSelectTab={(tab) => {
            setActiveTab(tab);
            if (tab === "models") {
              setSelectedFamilyId(null);
              setSelectedVariantId(null);
            } else if (tab === "engines") {
              setSelectedEngineId(null);
            }
          }}
          onChangeTheme={handleThemeChange}
        />

        <main className="flex-1 min-w-0 overflow-y-auto px-4 sm:px-6 py-5">
          <div className="max-w-7xl mx-auto">
          {(settings.pending_downloads ?? []).length > 0 && (
            <div className="mb-4 ch-card rounded-xl p-3.5 text-xs flex flex-wrap items-center justify-between gap-3 border ch-divider">
              <div className="space-y-0.5">
                <div className="font-semibold">Queued Model Downloads from Setup</div>
                <div className="text-[var(--ch-muted)]">
                  {(settings.pending_downloads ?? [])
                    .map((d) => d.label || d.repo_id)
                    .join(" · ")}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    const queued = [...(settings.pending_downloads ?? [])];
                    let submitted = 0;
                    for (const item of queued) {
                      try {
                        let fname = item.filename ?? "";
                        if (!fname) {
                          const [owner, repo] = item.repo_id.split("/", 2);
                          if (owner && repo) {
                            const filesRes = await api.getHfFiles(owner, repo);
                            const allowedExts = hfExtensionsFromEngines(engines);
                            const match = filesRes.files.find((f) =>
                              allowedExts.some((ext) => f.path.toLowerCase().endsWith(ext)),
                            );
                            fname = match?.path ?? filesRes.files[0]?.path ?? "";
                          }
                        }
                        if (fname) {
                          await api.downloadHf(item.repo_id, fname);
                          submitted += 1;
                        }
                      } catch (err) {
                        showToast(
                          `Download failed for ${item.repo_id}: ${err instanceof Error ? err.message : String(err)}`,
                        );
                      }
                    }
                    if (submitted > 0) {
                      showToast(
                        `Queued ${submitted} download job(s). Track progress on Models page.`,
                      );
                    }
                  }}
                  className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
                >
                  Download Now
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    const next = { ...settings, pending_downloads: [] };
                    await handleSaveSettings(next);
                  }}
                  className="px-2.5 py-1.5 rounded-lg ch-btn"
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}
          {activeTab === "launchpad" && (
            <LaunchpadPage
              slots={slots}
              artifacts={artifacts}
              engines={engines}
              hardware={hardware}
              settings={settings}
              roles={roles}
              routerStatus={mergedRouterStatus}
              matrixRows={matrixRows}
              onActivateMode={handleActivateMode}
              onInspectSlot={(id, tab) => {
                setInspectorSlotId(id);
                setInspectorTab(tab);
              }}
              onToggleStar={handleToggleStar}
              onDuplicateSlot={handleDuplicateSlot}
              onToggleLaunch={handleToggleLaunch}
              onGoToModels={() => {
                setSelectedFamilyId(null);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
            />
          )}

          {activeTab === "models" && (
            <ModelsPage
              families={families}
              slots={slots}
              engines={engines}
              templates={templates}
              loras={loras}
              matrixRows={matrixRows}
              hardware={hardware}
              settings={settings}
              roles={roles}
              routerStatus={mergedRouterStatus}
              wsDownloads={stream.downloads}
              selectedFamilyId={selectedFamilyId}
              selectedVariantId={selectedVariantId}
              engineFilter={modelsEngineFilter}
              onSelectFamily={setSelectedFamilyId}
              onSelectVariant={setSelectedVariantId}
              onClearEngineFilter={() => setModelsEngineFilter("all")}
              onRefreshAll={loadAll}
              onCreateConfigForVariant={handleCreateConfigForVariant}
              onInspectSlot={(id, tab) => {
                setInspectorSlotId(id);
                setInspectorTab(tab);
              }}
              onToggleStar={handleToggleStar}
              onDuplicateSlot={handleDuplicateSlot}
              onToggleLaunch={handleToggleLaunch}
              onOpenBenchmarksForFamily={(famName) => {
                setBenchFamilyFilter(famName);
                setBenchEngineFilter("all");
                setActiveTab("benchmarks");
              }}
              onToast={showToast}
            />
          )}

          {activeTab === "engines" && (
            <EnginesPage
              updates={updates}
              engines={engines}
              families={families}
              slots={slots}
              matrixRows={matrixRows}
              selectedEngineId={selectedEngineId}
              onSelectEngine={setSelectedEngineId}
              onOpenModelsForEngine={(component) => {
                setModelsEngineFilter(component);
                setSelectedFamilyId(null);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
              onOpenBenchmarksForEngine={(component) => {
                setBenchEngineFilter(component);
                setBenchFamilyFilter("all");
                setActiveTab("benchmarks");
              }}
              onOpenVariant={(famId, artId) => {
                setSelectedFamilyId(famId);
                setSelectedVariantId(artId);
                setActiveTab("models");
              }}
              onInspectSlot={(id, tab) => {
                setInspectorSlotId(id);
                setInspectorTab(tab);
              }}
              onRefreshAll={loadAll}
              onToast={showToast}
            />
          )}

          {activeTab === "benchmarks" && (
            <BenchmarksPage
              rows={matrixRows}
              communityRows={communityRows}
              families={families}
              slots={slots}
              settings={settings}
              engineFilter={benchEngineFilter}
              familyFilter={benchFamilyFilter}
              onEngineFilterChange={setBenchEngineFilter}
              onFamilyFilterChange={setBenchFamilyFilter}
              onImportCommunityRows={(imported) => setCommunityRows((prev) => [...prev, ...imported])}
              onOpenFamily={(famId) => {
                setSelectedFamilyId(famId);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
              onApplyRecipeAsSlot={handleApplyRecipeAsSlot}
              onRefreshAll={loadAll}
              onToast={showToast}
            />
          )}

          {activeTab === "rig" && (
            <RigPage
              hardware={hardware}
              liveGpus={stream.gpus}
              liveHost={stream.host}
              settings={settings}
              roles={roles}
              systemStatus={systemStatus}
              onRescanHardware={handleRescanHardware}
              onActivateMode={handleActivateMode}
              onActivatePowerProfile={handleActivatePowerProfile}
              onGoToSettings={() => setActiveTab("settings")}
            />
          )}

          {activeTab === "settings" && (
            <SettingsPage
              settings={settings}
              hardware={hardware}
              systemStatus={systemStatus}
              egressEvents={egressEvents}
              onSaveSettings={handleSaveSettings}
              onThemeChange={handleThemeChange}
              onRescanHardware={handleRescanHardware}
              onToast={showToast}
            />
          )}

          {activePlugin && <PluginHostPage plugin={activePlugin} />}
          </div>
        </main>

        {/* Persistent Right Model Serving Panel (Apollo-style) */}
        <ServingDrawer
          open={servingOpen}
          routerStatus={mergedRouterStatus}
          roles={roles}
          slots={slots}
          settings={settings}
          systemStatus={systemStatus}
          onClose={() => setServingOpen(false)}
          onActivateMode={handleActivateMode}
          onActivatePowerProfile={handleActivatePowerProfile}
          onLoadSlot={(slot) => handleToggleLaunch(slot, false)}
          onTestSlot={(slotId) => {
            setInspectorSlotId(slotId);
            setInspectorTab("test");
          }}
          onOpenConnect={() => setConnectOpen(true)}
          onApplyConfig={async (force) => {
            try {
              const res = await api.applyRouterConfig(force);
              await loadAll();
              showToast(`Router config ${res.status}`);
            } catch (err) {
              showToast(`Apply failed: ${err instanceof Error ? err.message : String(err)}`);
            }
          }}
          onPauseAll={async () => {
            await api.pauseRouter().catch(() => {});
            showToast("Router paused");
          }}
          onResumeAll={async () => {
            await api.resumeRouter().catch(() => {});
            showToast("Router resumed");
          }}
          onStopSlot={async (slotId) => {
            await api.pauseRouter(slotId).catch(() => {});
            showToast(`Paused ${slotId}`);
          }}
        />
      </div>

      {/* Overlays */}
      <SlotInspector
        slot={inspectedSlot}
        initialTab={inspectorTab}
        hardware={hardware}
        settings={settings}
        roles={roles}
        artifact={inspectedArtifact}
        family={inspectedFamily}
        templates={templates}
        loras={loras}
        engines={engines}
        isLoaded={inspectedLoaded}
        onClose={() => setInspectorSlotId(null)}
        onSaveSlot={handleSaveSlot}
        onDeleteSlot={handleDeleteSlot}
        onDuplicateSlot={handleDuplicateSlot}
        onPinToRole={handlePinToRole}
        onToggleLaunch={handleToggleLaunch}
        onOpenVariant={(famId, artId) => {
          setInspectorSlotId(null);
          setSelectedFamilyId(famId);
          setSelectedVariantId(artId);
          setActiveTab("models");
        }}
        onToast={showToast}
      />

      <QuickConnectModal
        open={connectOpen}
        slots={slots}
        roles={roles}
        settings={settings}
        onClose={() => setConnectOpen(false)}
      />

      <CommandPalette
        open={cmdkOpen}
        slots={slots}
        families={families}
        adapters={updates?.adapters ?? []}
        roles={roles}
        onClose={() => setCmdkOpen(false)}
        onNavigateTab={(tab) => setActiveTab(tab)}
        onOpenFamily={(famId) => {
          setSelectedFamilyId(famId);
          setSelectedVariantId(null);
          setActiveTab("models");
        }}
        onOpenEngine={(comp) => {
          setSelectedEngineId(comp);
          setActiveTab("engines");
        }}
        onInspectSlot={(slotId) => {
          setInspectorSlotId(slotId);
          setInspectorTab("overview");
        }}
        onActivateMode={handleActivateMode}
      />

      {authModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
          <div
            className="ch-card rounded-xl p-5 w-full max-w-md space-y-3 text-xs shadow-2xl border ch-divider"
            style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
          >
            <div className="font-semibold text-sm">Remote Access Authentication Required</div>
            <p className="text-[var(--ch-muted)]">
              Enter your <code>CHASSIS_ADMIN_TOKEN</code> (from <code>config/secrets.env</code>) to
              authenticate this browser session over LAN.
            </p>
            <input
              type="password"
              value={authTokenInput}
              onChange={(e) => setAuthTokenInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  void handleSubmitAdminToken();
                }
              }}
              placeholder="chs_..."
              autoFocus
              className="w-full px-3 py-2 rounded-lg ch-btn font-mono text-xs"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setAuthModalOpen(false)}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleSubmitAdminToken()}
                className="px-3 py-1.5 rounded-lg font-semibold ch-btn-primary"
              >
                Authenticate
              </button>
            </div>
          </div>
        </div>
      )}

      {toastMsg && (
        <div
          className="fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-lg text-xs font-medium shadow-xl border ch-divider"
          style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
        >
          {toastMsg}
        </div>
      )}
    </div>
  );
}
