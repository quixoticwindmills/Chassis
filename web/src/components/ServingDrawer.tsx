import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Loader2,
  Play,
  Power,
  Terminal,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import { useDownloadStream, useRouterStreamState, isDownloadDismissed } from "../api/useTelemetryStream";
import { isActiveStatus } from "../utils/format";
import type {
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  RunConfig,
  SystemStatus,
  UpdatesPayload,
} from "../types/chassis";
import {
  isModelLoadingState,
  isModelReadyState,
  isModelStoppingState,
} from "./serving/helpers";
import { ActiveModelsSection } from "./serving/ActiveModelsSection";
import { JobsAndPowerSection } from "./serving/JobsAndPowerSection";
import { QuickSwitchSection } from "./serving/QuickSwitchSection";
import type { BenchmarkRunItem, EngineJobItem } from "./serving/types";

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
  onInspectConfig: (configId: string) => void;
  onOpenConnect: () => void;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
  updates?: UpdatesPayload | null;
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
  onInspectConfig,
  onOpenConnect,
  onActivatePowerProfile,
  updates: updatesProp,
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

  const { downloads: wsDownloads } = useDownloadStream();
  const { authBlocked } = useRouterStreamState();
  const [hydratedDownloads, setHydratedDownloads] = useState<Record<string, (typeof wsDownloads)[string]>>({});
  const downloads = Object.values({ ...hydratedDownloads, ...wsDownloads }).filter(
    (d) => !isDownloadDismissed(d.job_id),
  );
  const [engineJobs, setEngineJobs] = useState<EngineJobItem[]>([]);
  const [benchRuns, setBenchRuns] = useState<BenchmarkRunItem[]>([]);
  const updates = updatesProp ?? null;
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
        api.listEngineJobs(),
        api.getBenchmarkRuns(8),
        api.listDownloads(),
      ]);
      if (results[0].status === "fulfilled") setEngineJobs(results[0].value.jobs ?? []);
      if (results[1].status === "fulfilled") {
        setBenchRuns(Array.isArray(results[1].value) ? results[1].value : []);
      }
      if (results[2].status === "fulfilled") {
        const next: Record<string, (typeof wsDownloads)[string]> = {};
        for (const job of results[2].value.downloads ?? []) {
          if (!isDownloadDismissed(job.job_id)) next[job.job_id] = job;
        }
        setHydratedDownloads(next);
      }
    } finally {
      setLoadingJobs(false);
    }
  }, []);

  const hasActiveJobs =
    downloads.some((d) => isActiveStatus(d.status)) ||
    engineJobs.some((j) => isActiveStatus(j.status)) ||
    benchRuns.some((r) => isActiveStatus(r.status));

  // Single initial fetch on open (skipped while auth-blocked).
  useEffect(() => {
    if (!open || authBlocked) return;
    void refreshData();
  }, [open, authBlocked, refreshData]);

  const prevJobsOpenRef = useRef(false);
  useEffect(() => {
    const wasOpen = prevJobsOpenRef.current;
    prevJobsOpenRef.current = jobsOpen;
    if (open && !authBlocked && jobsOpen && !wasOpen) void refreshData();
  }, [jobsOpen, open, authBlocked, refreshData]);

  useEffect(() => {
    if (!open || authBlocked) return;
    const interval = window.setInterval(
      () => void refreshData(),
      jobsOpen || hasActiveJobs ? 5000 : 15000,
    );
    return () => window.clearInterval(interval);
  }, [open, authBlocked, jobsOpen, hasActiveJobs, refreshData]);

  if (!open) return null;

  const settings = settingsProp;
  const powerEnabled = Boolean(systemStatusProp?.power_enabled);

  const routerRunning = Boolean(
    (routerStatus?.process.running || routerStatus?.live.connected) &&
      !routerStatus?.live.paused_all,
  );
  const modelStates = routerStatus?.live.model_states ?? {};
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

  const rawRouterHost = settings?.lan_enabled ? window.location.hostname : settings?.router_host || "127.0.0.1";
  const routerHost = rawRouterHost === "0.0.0.0" || rawRouterHost === "::" || rawRouterHost === "[::]" ? "127.0.0.1" : rawRouterHost;
  const routerPort = settings?.router_port || 8080;
  const displayUrl = `http://${routerHost}:${routerPort}/v1`;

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

        <ActiveModelsSection
          activeConfigs={activeConfigs}
          activeIds={activeIds}
          allConfigs={configs}
          loadedIds={loadedIds}
          loadingIds={loadingIds}
          modelStates={modelStates}
          roles={roles}
          unloadingAll={unloadingAll}
          unloadingConfigIds={unloadingConfigIds}
          loadingConfigId={loadingConfigId}
          confirmUnload={confirmUnload}
          onConfirmUnloadChange={setConfirmUnload}
          onStopConfig={handleStopConfig}
          onUnloadAll={handleUnloadAll}
          onInspectConfig={onInspectConfig}
        />

        <QuickSwitchSection
          enabledConfigs={enabledConfigs}
          roles={roles}
          modelStates={modelStates}
          loadingConfigId={loadingConfigId}
          onLoad={handleLoad}
          onStopConfig={handleStopConfig}
          onInspectConfig={onInspectConfig}
        />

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

        <JobsAndPowerSection
          powerEnabled={powerEnabled}
          settings={settings}
          controlsOpen={controlsOpen}
          onControlsOpenChange={setControlsOpen}
          switchingPower={switchingPower}
          controlMsg={controlMsg}
          onPowerSwitch={handlePowerSwitch}
          jobsOpen={jobsOpen}
          onJobsOpenChange={setJobsOpen}
          downloads={downloads}
          engineJobs={engineJobs}
          benchRuns={benchRuns}
          updates={updates}
          loadingJobs={loadingJobs}
          onRefreshData={refreshData}
        />
      </div>
    </aside>
  );
}
