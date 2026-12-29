import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Gauge,
  Loader2,
  MessageSquare,
  Package,
  Play,
  Power,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Terminal,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DownloadJob,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  RunConfig,
  SystemStatus,
  UpdatesPayload,
} from "../types/chassis";

interface EngineJobItem {
  job_id?: string;
  id?: string;
  engine_id?: string;
  component?: string;
  status: string;
  stage?: string | null;
  progress?: number | null;
  message?: string | null;
  error?: string | null;
}

interface BenchmarkRunItem {
  run_id: string;
  status: string;
  mode: string;
  profile_name: string;
  config_id: string | null;
}

interface ServingDrawerProps {
  open: boolean;
  routerStatus: RouterStatus | null;
  roles: RolesConfig | null;
  configs: RunConfig[];
  settings?: SettingsConfig;
  systemStatus?: SystemStatus | null;
  onClose: () => void;
  onApplyConfig: (force: boolean) => void | Promise<void>;
  onPauseAll: () => void | Promise<void>;
  onResumeAll: () => void | Promise<void>;
  onLoadConfig: (config: RunConfig) => void | Promise<void>;
  onStopConfig: (configId: string) => void | Promise<void>;
  onTestConfig: (configId: string) => void;
  onOpenConnect: () => void;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
}

function configAccentColor(config: RunConfig, roles: RolesConfig | null): string | null {
  return roles?.roles.find((r) => r.config_id === config.config_id)?.color ?? null;
}
function pinnedRolesFor(config: RunConfig, roles: RolesConfig | null) {
  return (roles?.roles ?? []).filter((r) => r.config_id === config.config_id);
}
function RoleBadges({ config, roles }: { config: RunConfig; roles: RolesConfig | null }) {
  const rs = pinnedRolesFor(config, roles);
  if (!rs.length) return null;
  return <span className="flex gap-1 flex-wrap">{rs.map((r) => <span key={r.id} className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-medium" style={{ backgroundColor: `color-mix(in srgb, ${r.color} 18%, transparent)`, color: r.color }}><span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: r.color }} />{r.label}</span>)}</span>;
}

function isActiveStatus(status: string): boolean {
  return ["queued", "pending", "running", "downloading", "installing", "starting"].includes(
    status.toLowerCase(),
  );
}

function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

function statusPillClass(status: string): string {
  const s = status.toLowerCase();
  if (s === "completed" || s === "done" || s === "succeeded" || s === "pass") return "ch-pill-ok";
  if (s === "failed" || s === "error" || s === "cancelled" || s === "fail") return "ch-pill-err";
  if (isActiveStatus(s)) return "ch-pill-warn";
  return "ch-surface";
}

function placementBadge(config: RunConfig): string {
  const gpus = config.placement.gpus;
  if (gpus.length > 1) return `${gpus.length}× GPU`;
  if (gpus.length === 1) return gpus[0].pool.toUpperCase();
  return "Auto";
}

function shortEngine(comp: string): string {
  if (!comp.includes(":")) return comp;
  const [family, variant] = comp.split(":", 2);
  return variant === "baseline" ? family : variant;
}

export function ServingDrawer({
  open,
  routerStatus,
  roles,
  configs,
  settings: settingsProp,
  systemStatus: systemStatusProp,
  onApplyConfig,
  onPauseAll,
  onResumeAll,
  onLoadConfig,
  onStopConfig,
  onTestConfig,
  onOpenConnect,
  onActivatePowerProfile,
}: ServingDrawerProps) {
  const [confirmUnload, setConfirmUnload] = useState(false);
  const [unloadingAll, setUnloadingAll] = useState(false);
  const [unloadingConfigIds, setUnloadingConfigIds] = useState<string[]>([]);
  const [togglingApi, setTogglingApi] = useState(false);
  const [copiedUrl, setCopiedUrl] = useState(false);
  const [loadingConfigId, setLoadingConfigId] = useState<string | null>(null);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [jobsOpen, setJobsOpen] = useState(false);

  const [switchingPower, setSwitchingPower] = useState<string | null>(null);
  const [controlMsg, setControlMsg] = useState<string | null>(null);

  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [engineJobs, setEngineJobs] = useState<EngineJobItem[]>([]);
  const [benchRuns, setBenchRuns] = useState<BenchmarkRunItem[]>([]);
  const [updates, setUpdates] = useState<UpdatesPayload | null>(null);
  const [loadingJobs, setLoadingJobs] = useState(false);

  useEffect(() => {
    if (!confirmUnload) return;
    const t = window.setTimeout(() => setConfirmUnload(false), 4000);
    return () => window.clearTimeout(t);
  }, [confirmUnload]);

  const refreshData = useCallback(async () => {
    setLoadingJobs(true);
    try {
      const results = await Promise.allSettled([
        api.listDownloads(),
        api.listEngineJobs(),
        api.getBenchmarkRuns(8),
        api.getUpdates(),
      ]);
      if (results[0].status === "fulfilled") setDownloads(results[0].value.downloads ?? []);
      if (results[1].status === "fulfilled") setEngineJobs(results[1].value.jobs ?? []);
      if (results[2].status === "fulfilled") {
        setBenchRuns(Array.isArray(results[2].value) ? results[2].value : []);
      }
      if (results[3].status === "fulfilled") setUpdates(results[3].value);
    } finally {
      setLoadingJobs(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    refreshData();
    const interval = window.setInterval(refreshData, 6000);
    return () => window.clearInterval(interval);
  }, [open, refreshData]);

  if (!open) return null;

  const settings = settingsProp;
  const powerEnabled = Boolean(settings?.power_enabled || systemStatusProp?.power_enabled);

  const routerRunning = Boolean(
    (routerStatus?.process.running || routerStatus?.live.connected) &&
      !routerStatus?.live.paused_all,
  );
  const modelStates = routerStatus?.live.model_states ?? {};
  const isModelLoadingState = (st: string | undefined) =>
    st === "starting" || st === "loading";
  const isModelStoppingState = (st: string | undefined) =>
    st === "stopping" || st === "unloading";
  const isModelReadyState = (st: string | undefined) =>
    st === "ready" || st === "running";
  const loadedIds = Object.entries(modelStates)
    .filter(([, st]) => isModelReadyState(st))
    .map(([id]) => id);
  const loadingIds = Object.entries(modelStates)
    .filter(([, st]) => isModelLoadingState(st))
    .map(([id]) => id);
  const stoppingIds = Object.entries(modelStates)
    .filter(([, st]) => isModelStoppingState(st))
    .map(([id]) => id);
  const activeIds = Array.from(
    new Set([
      ...loadedIds,
      ...loadingIds,
      ...stoppingIds,
      ...unloadingConfigIds,
      ...(loadingConfigId ? [loadingConfigId] : []),
    ]),
  );
  const activeSet = new Set(activeIds);

  const enabledConfigs = configs.filter((s) => s.enabled);
  const activeConfigs = enabledConfigs.filter((s) => activeSet.has(s.config_id));
  const inactiveConfigs = enabledConfigs.filter((s) => !activeSet.has(s.config_id));

  const rawRouterHost = settings?.lan_enabled ? window.location.hostname : settings?.router_host || "127.0.0.1";
  const routerHost = rawRouterHost === "0.0.0.0" || rawRouterHost === "::" || rawRouterHost === "[::]" ? "127.0.0.1" : rawRouterHost;
  const routerPort = settings?.router_port || 8080;
  const displayUrl = `http://${routerHost}:${routerPort}/v1`;

  const activeDownloads = downloads.filter((d) => isActiveStatus(d.status));
  const activeEngineJobs = engineJobs.filter((j) => isActiveStatus(j.status));
  const activeBenchRuns = benchRuns.filter((r) => isActiveStatus(r.status));
  const totalActiveJobs = activeDownloads.length + activeEngineJobs.length + activeBenchRuns.length;
  const lockedComponents = Object.entries(updates?.upstream_lock?.components ?? {});

  const copyEndpoint = async () => {
    try {
      await navigator.clipboard.writeText(displayUrl);
      setCopiedUrl(true);
      window.setTimeout(() => setCopiedUrl(false), 1500);
    } catch {
      /* ignore */
    }
  };

  const handleLoad = async (config: RunConfig) => {
    setLoadingConfigId(config.config_id);
    try {
      await onLoadConfig(config);
    } finally {
      setLoadingConfigId((cur) => (cur === config.config_id ? null : cur));
    }
  };

  const handleStopConfig = async (configId: string) => {
    setUnloadingConfigIds((prev) => (prev.includes(configId) ? prev : [...prev, configId]));
    try {
      await onStopConfig(configId);
    } finally {
      setUnloadingConfigIds((prev) => prev.filter((id) => id !== configId));
    }
  };

  const handleUnloadAll = async () => {
    setUnloadingAll(true);
    try {
      await onPauseAll();
    } finally {
      setUnloadingAll(false);
    }
  };

  const handleToggleApi = async (resume: boolean) => {
    setTogglingApi(true);
    try {
      if (resume) await onResumeAll();
      else await onPauseAll();
    } finally {
      setTogglingApi(false);
    }
  };

  const handlePowerSwitch = async (profileId: string) => {
    setSwitchingPower(profileId);
    setControlMsg(null);
    try {
      if (onActivatePowerProfile) await onActivatePowerProfile(profileId);
      else await api.activatePowerProfile(profileId);
      setControlMsg(`Power profile: ${profileId}`);
    } catch (err) {
      setControlMsg(`Power failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSwitchingPower(null);
    }
  };

  return (
    <aside
      className="w-76 xl:w-80 shrink-0 border-l ch-divider flex flex-col h-full overflow-y-auto"
      style={{ backgroundColor: "var(--ch-sidebar)" }}
    >
      <div className="p-3.5 space-y-4">
        {/* Header + Inference API Controls */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
              <Zap className="h-3.5 w-3.5" style={{ color: "var(--ch-accent)" }} />
              Model Serving
            </div>
            <div className="flex items-center gap-1">
              {!routerRunning ? (
                <button
                  type="button"
                  disabled={togglingApi}
                  onClick={() => handleToggleApi(true)}
                  className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-white transition disabled:opacity-60"
                  style={{ backgroundColor: "#059669" }}
                >
                  {togglingApi ? <Loader2 className="h-3 w-3 animate-spin" /> : <Play className="h-3 w-3" />}
                  {togglingApi ? "Starting…" : "Start API"}
                </button>
              ) : (
                <button
                  type="button"
                  disabled={togglingApi}
                  onClick={() => handleToggleApi(false)}
                  title="Pause model-serving API proxy and unload models"
                  className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] ch-btn text-[var(--ch-muted)] hover:text-[var(--ch-err)] disabled:opacity-60"
                >
                  {togglingApi ? <Loader2 className="h-3 w-3 animate-spin" /> : <Power className="h-3 w-3" />}
                  {togglingApi ? "Pausing…" : "Pause API"}
                </button>
              )}
            </div>
          </div>
          {!routerRunning && (
            <p className="text-[11px] text-[var(--ch-muted)] leading-snug">
              Inference API (:{routerPort}) is paused. Click <b>Load</b> on any model to warm-load
              it, or resume the router.
            </p>
          )}
        </div>

        {/* Pending Staged Config Banner */}
        {routerStatus?.pending_staged && (
          <div
            className="rounded-lg border p-2.5 space-y-2 text-[11px]"
            style={{
              borderColor: "color-mix(in srgb, var(--ch-warn) 42%, transparent)",
              backgroundColor: "color-mix(in srgb, var(--ch-warn) 10%, transparent)",
            }}
          >
            <div className="font-medium" style={{ color: "var(--ch-warn)" }}>
              Pending config changes
            </div>
            <div className="text-[var(--ch-muted)]">
              Staged in <code>llama-swap.pending.yaml</code> to avoid interrupting active streams.
            </div>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => onApplyConfig(false)}
                className="flex-1 rounded py-1 ch-btn font-medium"
              >
                Apply Idle
              </button>
              <button
                type="button"
                onClick={() => onApplyConfig(true)}
                className="flex-1 rounded py-1 font-semibold"
                style={{ backgroundColor: "var(--ch-warn)", color: "#09090b" }}
              >
                Force Apply
              </button>
            </div>
          </div>
        )}

        {/* Active / Loaded & Loading Models */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
            <span>
              Currently Loaded ({loadedIds.length})
              {loadingIds.length > 0 ? ` · ${loadingIds.length} loading` : ""}
            </span>
          </div>
          {activeConfigs.length === 0 && activeIds.length === 0 ? (
            <div className="rounded-xl border border-dashed ch-divider p-3.5 text-center text-xs text-[var(--ch-muted)]">
              No models in VRAM right now.
            </div>
          ) : (
            <>
              {activeConfigs.map((s) => {
                const accentHex = configAccentColor(s, roles);
                const rawState = modelStates[s.config_id];
                const isStopping =
                  unloadingAll ||
                  isModelStoppingState(rawState) ||
                  unloadingConfigIds.includes(s.config_id);
                const isLoading =
                  !isStopping &&
                  (isModelLoadingState(rawState) ||
                    (loadingConfigId === s.config_id && !isModelReadyState(rawState)));
                const stateLabel = isStopping ? "unloading" : isLoading ? "loading" : rawState || "ready";
                const toneVar = isStopping
                  ? "var(--ch-err)"
                  : isLoading
                    ? "var(--ch-warn)"
                    : "var(--ch-success)";
                return (
                  <div
                    key={s.config_id}
                    className="rounded-xl border p-3 space-y-2"
                    style={{
                      borderColor: `color-mix(in srgb, ${toneVar} 38%, transparent)`,
                      borderLeftWidth: "2px",
                      borderLeftColor: isStopping || isLoading ? toneVar : (accentHex ?? "var(--ch-border)"),
                      backgroundColor: `color-mix(in srgb, ${toneVar} 5%, var(--ch-card))`,
                    }}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center justify-between gap-1.5">
                        <div className="flex items-center gap-1.5 min-w-0">
                          {isStopping || isLoading ? (
                            <Loader2
                              className="h-3 w-3 shrink-0 animate-spin"
                              style={{ color: toneVar }}
                            />
                          ) : (
                            <span
                              className="h-2 w-2 rounded-full shrink-0"
                              style={{ backgroundColor: "var(--ch-success)" }}
                            />
                          )}
                          <span className="text-xs font-semibold truncate">
                            {s.display_name || s.config_id}
                          <RoleBadges config={s} roles={roles} />
                          </span>
                        </div>
                        <span
                          className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium shrink-0 ${
                            isStopping ? "ch-pill-err" : isLoading ? "ch-pill-warn" : "ch-pill-ok"
                          }`}
                        >
                          {isStopping ? "Unloading" : isLoading ? "Loading" : "Loaded"}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono text-[var(--ch-muted)] mt-0.5 truncate">
                        {shortEngine(s.engine_component)} · {placementBadge(s)} ·{" "}
                        {Math.round(s.runtime.n_ctx / 1024)}K · {stateLabel}
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 pt-0.5">
                      <button
                        type="button"
                        disabled={isLoading || isStopping}
                        onClick={() => onTestConfig(s.config_id)}
                        title={
                          isStopping
                            ? "Model is unloading"
                            : isLoading
                              ? "Wait until model finishes loading"
                              : "Test model"
                        }
                        className="flex-1 inline-flex items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] ch-btn disabled:opacity-45 disabled:cursor-not-allowed"
                      >
                        <MessageSquare className="h-3 w-3" /> Test
                      </button>
                      <button
                        type="button"
                        disabled={isStopping}
                        onClick={() => handleStopConfig(s.config_id)}
                        className="flex-1 inline-flex items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] ch-btn hover:text-[var(--ch-err)] disabled:opacity-50"
                      >
                        {isStopping && <Loader2 className="h-3 w-3 animate-spin" />}
                        {isStopping ? "Unloading…" : isLoading ? "Cancel" : "Unload"}
                      </button>
                    </div>
                  </div>
                );
              })}

              {activeIds
                .filter((id) => !configs.some((s) => s.config_id === id))
                .map((id) => {
                  const isStopping =
                    unloadingAll ||
                    isModelStoppingState(modelStates[id]) ||
                    unloadingConfigIds.includes(id);
                  const isLoading = !isStopping && isModelLoadingState(modelStates[id]);
                  const toneVar = isStopping
                    ? "var(--ch-err)"
                    : isLoading
                      ? "var(--ch-warn)"
                      : "var(--ch-success)";
                  return (
                    <div
                      key={id}
                      className="rounded-xl border p-2.5 flex items-center justify-between gap-2 text-xs"
                      style={{
                        borderColor: `color-mix(in srgb, ${toneVar} 35%, transparent)`,
                        backgroundColor: `color-mix(in srgb, ${toneVar} 5%, transparent)`,
                      }}
                    >
                      <span className="flex items-center gap-1.5 font-mono truncate">
                        {(isLoading || isStopping) && (
                          <Loader2 className="h-3 w-3 shrink-0 animate-spin" style={{ color: toneVar }} />
                        )}
                        <span className="truncate">{id}</span>
                      </span>
                      <button
                        type="button"
                        disabled={isStopping}
                        onClick={() => handleStopConfig(id)}
                        className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] ch-btn hover:text-[var(--ch-err)] disabled:opacity-50"
                      >
                        {isStopping ? "Unloading…" : isLoading ? "Cancel" : "Unload"}
                      </button>
                    </div>
                  );
                })}

              <button
                type="button"
                disabled={unloadingAll}
                onClick={() => {
                  if (!confirmUnload) {
                    setConfirmUnload(true);
                    return;
                  }
                  setConfirmUnload(false);
                  void handleUnloadAll();
                }}
                className="w-full flex items-center justify-center gap-1.5 rounded-lg border py-1.5 text-[11px] transition ch-btn disabled:opacity-70 disabled:cursor-wait"
                style={
                  confirmUnload || unloadingAll
                    ? {
                        borderColor: "color-mix(in srgb, var(--ch-err) 60%, transparent)",
                        backgroundColor: "color-mix(in srgb, var(--ch-err) 16%, transparent)",
                        color: "var(--ch-err)",
                        fontWeight: 600,
                      }
                    : undefined
                }
              >
                {unloadingAll ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Square className="h-3 w-3" />
                )}
                {unloadingAll
                  ? "Unloading All VRAM…"
                  : confirmUnload
                    ? "Click again to Unload All VRAM"
                    : "Unload All VRAM"}
              </button>
            </>
          )}
        </div>

        {/* Quick Switch List */}
        <div className="border-t ch-divider pt-3 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
            Quick Switch ({inactiveConfigs.length})
          </div>
          {inactiveConfigs.length === 0 ? (
            <div className="text-xs text-[var(--ch-muted)]">
              {enabledConfigs.length === 0
                ? "Create a Config on the Models page."
                : "All configured Configs are loaded."}
            </div>
          ) : (
            <div className="space-y-1.5">
              {inactiveConfigs.map((s) => {
                const isBusy = loadingConfigId === s.config_id;
                const accentHex = configAccentColor(s, roles);
                return (
                  <div
                    key={s.config_id}
                    className="rounded-lg border ch-divider px-2.5 py-2 flex items-center justify-between gap-2 transition ch-card"
                    style={{
                      borderLeftWidth: "2px",
                      borderLeftColor: accentHex ?? "var(--ch-border)",
                    }}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span
                          className="h-1.5 w-1.5 rounded-full shrink-0"
                          style={{ backgroundColor: accentHex ?? "var(--ch-border)" }}
                        />
                        <span className="text-xs font-medium truncate">
                          {s.display_name || s.config_id}
                          <RoleBadges config={s} roles={roles} />
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-[var(--ch-muted)] pl-3 truncate">
                        {shortEngine(s.engine_component)} · {placementBadge(s)} ·{" "}
                        {Math.round(s.runtime.n_ctx / 1024)}K
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={loadingConfigId !== null}
                      onClick={() => handleLoad(s)}
                      className="shrink-0 flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium ch-btn disabled:opacity-50"
                    >
                      {isBusy ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Play className="h-3 w-3" />
                      )}
                      {isBusy ? "Loading" : "Load"}
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Live Endpoint & Quick Connect */}
        <div className="border-t ch-divider pt-3 space-y-2 text-[11px]">
          <div className="flex items-center justify-between gap-1.5 rounded-lg border ch-divider px-2.5 py-1.5 font-mono ch-surface">
            <span className="truncate" title={displayUrl}>
              {displayUrl}
            </span>
            <button
              type="button"
              onClick={copyEndpoint}
              title="Copy API URL"
              className="shrink-0 text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
            >
              {copiedUrl ? (
                <Check className="h-3.5 w-3.5" style={{ color: "var(--ch-success)" }} />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
          <button
            type="button"
            onClick={onOpenConnect}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] ch-btn"
          >
            <Terminal className="h-3.5 w-3.5" /> Client Connect Snippets
          </button>
        </div>

        {/* Collapsible Rig Controls (Power) (Mode + Power Profile) */}
        <div className="border-t ch-divider pt-2.5 text-xs">
          <button
            type="button"
            onClick={() => setControlsOpen((o) => !o)}
            className="w-full flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
          >
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="h-3 w-3" /> Rig Controls (Power)
            </span>
            {controlsOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>

          {controlsOpen && (
            <div className="mt-2.5 space-y-2.5">

              {powerEnabled && settings && (
                <div className="space-y-1">
                  <div className="text-[11px] text-[var(--ch-muted)]">Power Profile</div>
                  <div className="flex flex-wrap gap-1 p-0.5 rounded-lg ch-surface">
                    {settings.power_profiles.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        disabled={switchingPower !== null}
                        onClick={() => handlePowerSwitch(p.id)}
                        className={`flex-1 min-w-[64px] px-2 py-1 rounded-md text-[11px] transition ${
                          settings.active_power_profile === p.id
                            ? "ch-card font-semibold"
                            : "text-[var(--ch-muted)]"
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {controlMsg && <div className="text-[11px] text-[var(--ch-muted)]">{controlMsg}</div>}
            </div>
          )}
        </div>

        {/* Collapsible Background Jobs */}
        <div className="border-t ch-divider pt-2.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setJobsOpen((o) => !o)}
              className="flex-1 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
            >
              <span className="inline-flex items-center gap-1.5">
                <Activity className="h-3 w-3" /> Background Jobs
                {totalActiveJobs > 0 && (
                  <span className="px-1.5 py-0.2 rounded-full ch-pill-warn font-mono text-[10px]">
                    {totalActiveJobs}
                  </span>
                )}
              </span>
              {jobsOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>
            {jobsOpen && (
              <button
                type="button"
                disabled={loadingJobs}
                onClick={refreshData}
                className="p-1 rounded ch-btn"
                title="Refresh jobs"
              >
                <RefreshCw className={`h-3 w-3 ${loadingJobs ? "animate-spin" : ""}`} />
              </button>
            )}
          </div>

          {jobsOpen && (
            <div className="mt-2.5 space-y-2.5 text-[11px]">
              {/* Downloads */}
              <div className="space-y-1">
                <div className="inline-flex items-center gap-1 text-[var(--ch-muted)]">
                  <Download className="h-3 w-3" /> Downloads ({downloads.length})
                </div>
                {downloads.length === 0 ? (
                  <div className="text-[var(--ch-muted)]">None</div>
                ) : (
                  downloads.slice(0, 3).map((job) => (
                    <div key={job.job_id} className="ch-surface rounded-md p-2 space-y-0.5 tnum">
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono truncate">{job.repo_id}</span>
                        <span className={`px-1.5 py-0.2 rounded-full text-[10px] ${statusPillClass(job.status)}`}>
                          {job.status}
                        </span>
                      </div>
                      {job.total_bytes > 0 && (
                        <div className="text-[10px] font-mono text-[var(--ch-muted)]">
                          {fmtBytes(job.bytes_downloaded)} / {fmtBytes(job.total_bytes)}
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>

              {/* Engine Jobs */}
              <div className="space-y-1">
                <div className="inline-flex items-center gap-1 text-[var(--ch-muted)]">
                  <Package className="h-3 w-3" /> Engine Jobs ({engineJobs.length})
                </div>
                {engineJobs.length === 0 ? (
                  <div className="text-[var(--ch-muted)]">None</div>
                ) : (
                  engineJobs.slice(0, 3).map((job, idx) => (
                    <div
                      key={job.job_id || job.id || idx}
                      className="ch-surface rounded-md p-2 flex items-center justify-between gap-1"
                    >
                      <span className="font-mono truncate">{job.engine_id || job.component}</span>
                      <span className={`px-1.5 py-0.2 rounded-full text-[10px] ${statusPillClass(job.status)}`}>
                        {job.status}
                      </span>
                    </div>
                  ))
                )}
              </div>

              {/* Benchmarks */}
              <div className="space-y-1">
                <div className="inline-flex items-center gap-1 text-[var(--ch-muted)]">
                  <Gauge className="h-3 w-3" /> Benchmarks ({benchRuns.length})
                </div>
                {benchRuns.length === 0 ? (
                  <div className="text-[var(--ch-muted)]">None</div>
                ) : (
                  benchRuns.slice(0, 3).map((run) => (
                    <div
                      key={run.run_id}
                      className="ch-surface rounded-md p-2 flex items-center justify-between gap-1"
                    >
                      <span className="font-mono truncate">{run.config_id || run.run_id}</span>
                      <span className={`px-1.5 py-0.2 rounded-full text-[10px] ${statusPillClass(run.status)}`}>
                        {run.status}
                      </span>
                    </div>
                  ))
                )}
              </div>

              {/* Locked components */}
              {lockedComponents.length > 0 && (
                <div className="space-y-1">
                  <div className="text-[var(--ch-muted)]">Installed ({lockedComponents.length})</div>
                  <div className="ch-surface rounded-md p-2 space-y-1 font-mono text-[10px]">
                    {lockedComponents.slice(0, 5).map(([comp, lock]) => (
                      <div key={comp} className="flex items-center justify-between gap-2">
                        <span className="truncate">{comp}</span>
                        <span className="text-[var(--ch-muted)] shrink-0">
                          {lock.active_version || "local"}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
