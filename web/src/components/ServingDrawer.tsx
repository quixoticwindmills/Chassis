import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Download,
  Gauge,
  Package,
  Pause,
  Play,
  RefreshCw,
  SlidersHorizontal,
  X,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DownloadJob,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  SlotConfig,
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
  created_at?: string;
  updated_at?: string;
  finished_at?: string | null;
}

interface BenchmarkRunItem {
  run_id: string;
  status: string;
  mode: string;
  profile_name: string;
  slot_id: string | null;
  created_at: string;
  updated_at: string;
}

interface ServingDrawerProps {
  open: boolean;
  routerStatus: RouterStatus | null;
  roles: RolesConfig | null;
  slots: SlotConfig[];
  settings?: SettingsConfig;
  systemStatus?: SystemStatus | null;
  onClose: () => void;
  onApplyConfig: (force: boolean) => void;
  onPauseAll: () => void;
  onResumeAll: () => void;
  onStopSlot: (slotId: string) => void;
  onActivateMode?: (modeId: string) => void;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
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
  if (s === "failed" || s === "error" || s === "cancelled" || s === "fail") {
    return "ch-pill-err";
  }
  if (isActiveStatus(s)) return "ch-pill-warn";
  return "ch-surface";
}

export function ServingDrawer({
  open,
  routerStatus,
  roles,
  slots,
  settings: settingsProp,
  systemStatus: systemStatusProp,
  onClose,
  onApplyConfig,
  onPauseAll,
  onResumeAll,
  onStopSlot,
  onActivateMode,
  onActivatePowerProfile,
}: ServingDrawerProps) {
  const [localSettings, setLocalSettings] = useState<SettingsConfig | null>(null);
  const [localSystemStatus, setLocalSystemStatus] = useState<SystemStatus | null>(null);
  const [localActiveMode, setLocalActiveMode] = useState<string | null>(null);
  const [switchingMode, setSwitchingMode] = useState<string | null>(null);
  const [switchingPower, setSwitchingPower] = useState<string | null>(null);
  const [controlMsg, setControlMsg] = useState<string | null>(null);

  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [engineJobs, setEngineJobs] = useState<EngineJobItem[]>([]);
  const [benchRuns, setBenchRuns] = useState<BenchmarkRunItem[]>([]);
  const [updates, setUpdates] = useState<UpdatesPayload | null>(null);
  const [loadingJobs, setLoadingJobs] = useState(false);

  const refreshData = useCallback(async () => {
    setLoadingJobs(true);
    try {
      const results = await Promise.allSettled([
        api.listDownloads(),
        api.listEngineJobs(),
        api.getBenchmarkRuns(10),
        api.getUpdates(),
        settingsProp ? Promise.resolve(settingsProp) : api.getSettings(),
        systemStatusProp !== undefined
          ? Promise.resolve(systemStatusProp)
          : api.getSystemStatus(),
      ]);

      if (results[0].status === "fulfilled") {
        setDownloads(results[0].value.downloads ?? []);
      }
      if (results[1].status === "fulfilled") {
        setEngineJobs(results[1].value.jobs ?? []);
      } else {
        setEngineJobs([]);
      }
      if (results[2].status === "fulfilled") {
        setBenchRuns(Array.isArray(results[2].value) ? results[2].value : []);
      }
      if (results[3].status === "fulfilled") {
        setUpdates(results[3].value);
      }
      if (results[4].status === "fulfilled" && !settingsProp) {
        setLocalSettings(results[4].value);
      }
      if (results[5].status === "fulfilled" && systemStatusProp === undefined) {
        setLocalSystemStatus(results[5].value);
      }
    } finally {
      setLoadingJobs(false);
    }
  }, [settingsProp, systemStatusProp]);

  useEffect(() => {
    if (!open) return;
    setLocalActiveMode(roles?.active_mode ?? null);
    refreshData();
    const interval = window.setInterval(refreshData, 4000);
    return () => window.clearInterval(interval);
  }, [open, refreshData, roles?.active_mode]);

  if (!open) return null;

  const settings = settingsProp ?? localSettings;
  const systemStatus = systemStatusProp !== undefined ? systemStatusProp : localSystemStatus;
  const powerEnabled = Boolean(settings?.power_enabled || systemStatus?.power_enabled);
  const currentModeId = localActiveMode ?? roles?.active_mode ?? null;

  const modelStates = routerStatus?.live.model_states ?? {};
  const runningEntries = Object.entries(modelStates).filter(
    ([, st]) => st === "ready" || st === "starting" || st === "running",
  );
  const activeModeLabel =
    (currentModeId && roles?.modes[currentModeId]?.label) || currentModeId || "Default";

  const activeDownloads = downloads.filter((d) => isActiveStatus(d.status));
  const activeEngineJobs = engineJobs.filter((j) => isActiveStatus(j.status));
  const activeBenchRuns = benchRuns.filter((r) => isActiveStatus(r.status));
  const totalActiveJobs =
    activeDownloads.length + activeEngineJobs.length + activeBenchRuns.length;

  const lockedComponents = Object.entries(updates?.upstream_lock?.components ?? {});

  const handleModeSwitch = async (modeId: string) => {
    setSwitchingMode(modeId);
    setControlMsg(null);
    try {
      if (onActivateMode) {
        await onActivateMode(modeId);
      } else {
        await api.activateMode(modeId);
      }
      setLocalActiveMode(modeId);
      setControlMsg(`Rig mode set to ${roles?.modes[modeId]?.label ?? modeId}`);
    } catch (err) {
      setControlMsg(`Mode switch failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSwitchingMode(null);
    }
  };

  const handlePowerSwitch = async (profileId: string) => {
    setSwitchingPower(profileId);
    setControlMsg(null);
    try {
      if (onActivatePowerProfile) {
        await onActivatePowerProfile(profileId);
      } else {
        await api.activatePowerProfile(profileId);
      }
      setLocalSettings((prev) => (prev ? { ...prev, active_power_profile: profileId } : prev));
      setControlMsg(`Power profile set to ${profileId}`);
    } catch (err) {
      setControlMsg(`Power switch failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSwitchingPower(null);
    }
  };

  const handleCancelDownload = async (jobId: string) => {
    try {
      await api.deleteDownload(jobId);
      await refreshData();
    } catch {
      // ignore cancel errors during refresh
    }
  };

  const handleCancelBench = async (runId: string) => {
    try {
      await api.cancelBenchmarkRun(runId);
      await refreshData();
    } catch {
      // ignore cancel errors during refresh
    }
  };

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end"
      style={{ backgroundColor: "rgba(0,0,0,0.42)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-md h-full overflow-y-auto border-l ch-divider p-5 flex flex-col gap-5"
        style={{ backgroundColor: "var(--ch-bg)" }}
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="font-semibold text-base">Serving Plane</h2>
            <div className="text-xs text-[var(--ch-muted)] mt-0.5">
              llama-swap ({routerStatus?.process.listen_addr ?? "127.0.0.1:8080"}) ·{" "}
              {activeModeLabel}
            </div>
          </div>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg ch-btn">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Router Health & In-Flight */}
        <div className="ch-card rounded-xl p-3.5 text-xs space-y-2 tnum">
          <div className="flex items-center justify-between">
            <span className="text-[var(--ch-muted)]">Router SSE</span>
            <span
              className={`px-2 py-0.5 rounded-full font-medium ${
                routerStatus?.live.connected ? "ch-pill-ok" : "ch-pill-warn"
              }`}
            >
              {routerStatus?.live.connected ? "Connected" : "Disconnected"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[var(--ch-muted)]">In-Flight Requests</span>
            <span className="font-mono font-semibold">
              {routerStatus?.live.in_flight_requests ?? 0}
            </span>
          </div>
          <div className="flex items-center gap-2 pt-2 border-t ch-divider">
            <button
              type="button"
              onClick={onPauseAll}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Pause className="w-3.5 h-3.5" />
              Pause Router
            </button>
            <button
              type="button"
              onClick={onResumeAll}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Play className="w-3.5 h-3.5" />
              Resume
            </button>
          </div>
        </div>

        {/* Consolidated Live Controls: Rig Mode & Power Profile */}
        <div className="ch-card rounded-xl p-3.5 text-xs space-y-3">
          <div className="flex items-center gap-1.5 font-medium text-[var(--ch-muted)]">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Live Rig Controls
          </div>

          {roles && Object.keys(roles.modes).length > 0 && (
            <div className="space-y-1.5">
              <div className="text-[var(--ch-muted)]">Rig Mode</div>
              <div
                className="flex flex-wrap items-center gap-1 p-0.5 rounded-lg border ch-divider"
                style={{ backgroundColor: "var(--ch-surface)" }}
              >
                {Object.entries(roles.modes).map(([id, mode]) => (
                  <button
                    key={id}
                    type="button"
                    disabled={switchingMode !== null}
                    onClick={() => handleModeSwitch(id)}
                    className={`flex-1 min-w-[80px] px-2.5 py-1 rounded-md transition ${
                      currentModeId === id ? "ch-card font-semibold" : "text-[var(--ch-muted)]"
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1 text-[var(--ch-muted)]">
                <Zap className="w-3 h-3 text-[var(--ch-accent)]" />
                Power Profile
              </span>
              {!powerEnabled && (
                <span className="text-[11px] text-[var(--ch-muted)]">Telemetry only</span>
              )}
            </div>
            {powerEnabled && settings ? (
              <div
                className="flex flex-wrap items-center gap-1 p-0.5 rounded-lg border ch-divider"
                style={{ backgroundColor: "var(--ch-surface)" }}
              >
                {settings.power_profiles.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    disabled={switchingPower !== null}
                    onClick={() => handlePowerSwitch(p.id)}
                    className={`flex-1 min-w-[70px] px-2.5 py-1 rounded-md transition ${
                      settings.active_power_profile === p.id
                        ? "ch-card font-semibold"
                        : "text-[var(--ch-muted)]"
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            ) : (
              <div className="ch-surface rounded-lg px-2.5 py-1.5 text-[var(--ch-muted)]">
                Enable power control in Settings to switch GPU power caps live.
              </div>
            )}
          </div>

          {controlMsg && (
            <div className="text-[11px] text-[var(--ch-muted)] pt-1 border-t ch-divider">
              {controlMsg}
            </div>
          )}
        </div>

        {/* Staged Router Config */}
        {routerStatus?.pending_staged && (
          <div className="p-3.5 rounded-xl ch-pill-warn text-xs space-y-2.5">
            <div className="font-semibold">Staged router edits pending</div>
            <p className="opacity-90">
              Validated edits are waiting in <code>llama-swap.pending.yaml</code> until in-flight
              streams finish.
            </p>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => onApplyConfig(false)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn-primary font-medium"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Apply Now
              </button>
              <button
                type="button"
                onClick={() => onApplyConfig(true)}
                className="px-2.5 py-1.5 rounded-lg ch-btn"
              >
                Force
              </button>
            </div>
          </div>
        )}

        {/* Active Slots */}
        <div className="space-y-2.5 text-xs">
          <div className="font-medium text-[var(--ch-muted)]">
            Active Slots ({runningEntries.length})
          </div>
          {runningEntries.length === 0 ? (
            <div className="ch-surface rounded-xl p-4 text-center text-[var(--ch-muted)]">
              No slots currently loaded in VRAM.
            </div>
          ) : (
            runningEntries.map(([slotId, st]) => {
              const slot = slots.find((s) => s.slot_id === slotId);
              return (
                <div
                  key={slotId}
                  className="ch-card rounded-xl p-3 flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-semibold truncate">{slot?.display_name || slotId}</div>
                    <div className="text-[var(--ch-muted)] font-mono">
                      {st} · {slot?.placement.gpus.map((g) => g.pool).join("+") || "—"}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onStopSlot(slotId)}
                    className="px-2.5 py-1 rounded-lg ch-btn-running shrink-0"
                  >
                    Pause
                  </button>
                </div>
              );
            })
          )}
        </div>

        {/* Unified Background Jobs */}
        <div className="space-y-3 text-xs pt-2 border-t ch-divider">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 font-medium text-[var(--ch-muted)]">
              <Activity className="w-3.5 h-3.5" />
              Background Jobs
              {totalActiveJobs > 0 && (
                <span className="px-1.5 py-0.5 rounded-full ch-pill-warn font-mono text-[10px]">
                  {totalActiveJobs} active
                </span>
              )}
            </div>
            <button
              type="button"
              disabled={loadingJobs}
              onClick={refreshData}
              className="p-1 rounded-lg ch-btn"
              title="Refresh background jobs"
            >
              <RefreshCw className={`w-3 h-3 ${loadingJobs ? "animate-spin" : ""}`} />
            </button>
          </div>

          {/* HF Downloads */}
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ch-muted)]">
              <Download className="w-3 h-3" />
              HF Downloads ({downloads.length})
            </div>
            {downloads.length === 0 ? (
              <div className="ch-surface rounded-lg px-3 py-2 text-[var(--ch-muted)]">
                No active or recent downloads.
              </div>
            ) : (
              downloads.slice(0, 5).map((job) => {
                const pct =
                  job.total_bytes > 0
                    ? Math.min(100, Math.round((job.bytes_downloaded / job.total_bytes) * 100))
                    : 0;
                const active = isActiveStatus(job.status);
                return (
                  <div key={job.job_id} className="ch-card rounded-lg p-2.5 space-y-1.5 tnum">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono truncate" title={job.repo_id}>
                        {job.repo_id}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium shrink-0 ${statusPillClass(
                          job.status,
                        )}`}
                      >
                        {job.status}
                      </span>
                    </div>
                    {job.filename && (
                      <div className="text-[11px] text-[var(--ch-muted)] truncate font-mono">
                        {job.filename}
                      </div>
                    )}
                    {job.total_bytes > 0 && (
                      <div className="space-y-1">
                        <div
                          className="h-1.5 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--ch-surface)" }}
                        >
                          <div
                            className="h-full rounded-full transition-all"
                            style={{ width: `${pct}%`, backgroundColor: "var(--ch-accent)" }}
                          />
                        </div>
                        <div className="flex items-center justify-between text-[10px] font-mono text-[var(--ch-muted)]">
                          <span>
                            {fmtBytes(job.bytes_downloaded)} / {fmtBytes(job.total_bytes)}
                          </span>
                          <span>{pct}%</span>
                        </div>
                      </div>
                    )}
                    {job.error && (
                      <div className="text-[11px] text-[var(--ch-err)] truncate">{job.error}</div>
                    )}
                    {active && (
                      <div className="flex justify-end">
                        <button
                          type="button"
                          onClick={() => handleCancelDownload(job.job_id)}
                          className="px-2 py-0.5 rounded ch-btn text-[11px]"
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>

          {/* Engine Install Jobs */}
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ch-muted)]">
              <Package className="w-3 h-3" />
              Engine Jobs ({engineJobs.length})
            </div>
            {engineJobs.length === 0 ? (
              <div className="ch-surface rounded-lg px-3 py-2 text-[var(--ch-muted)]">
                No active or recent engine install jobs.
              </div>
            ) : (
              engineJobs.slice(0, 5).map((job, idx) => {
                const key = job.job_id || job.id || `${job.engine_id || job.component}-${idx}`;
                return (
                  <div key={key} className="ch-card rounded-lg p-2.5 space-y-1 tnum">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono truncate">
                        {job.engine_id || job.component || key}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium shrink-0 ${statusPillClass(
                          job.status,
                        )}`}
                      >
                        {job.status}
                      </span>
                    </div>
                    {(job.stage || job.message) && (
                      <div className="text-[11px] text-[var(--ch-muted)] truncate">
                        {job.stage || job.message}
                      </div>
                    )}
                    {job.error && (
                      <div className="text-[11px] text-[var(--ch-err)] truncate">{job.error}</div>
                    )}
                  </div>
                );
              })
            )}
          </div>

          {/* Benchmarks */}
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ch-muted)]">
              <Gauge className="w-3 h-3" />
              Benchmarks ({benchRuns.length})
            </div>
            {benchRuns.length === 0 ? (
              <div className="ch-surface rounded-lg px-3 py-2 text-[var(--ch-muted)]">
                No benchmark runs recorded.
              </div>
            ) : (
              benchRuns.slice(0, 5).map((run) => {
                const active = isActiveStatus(run.status);
                return (
                  <div
                    key={run.run_id}
                    className="ch-card rounded-lg p-2.5 flex items-center justify-between gap-2 tnum"
                  >
                    <div className="min-w-0">
                      <div className="font-mono truncate">{run.slot_id || run.run_id}</div>
                      <div className="text-[10px] text-[var(--ch-muted)]">
                        {run.profile_name} · {run.mode}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium ${statusPillClass(
                          run.status,
                        )}`}
                      >
                        {run.status}
                      </span>
                      {active && (
                        <button
                          type="button"
                          onClick={() => handleCancelBench(run.run_id)}
                          className="px-2 py-0.5 rounded ch-btn text-[10px]"
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Update Status */}
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ch-muted)]">
              <RefreshCw className="w-3 h-3" />
              Update Status ({lockedComponents.length})
            </div>
            {lockedComponents.length === 0 ? (
              <div className="ch-surface rounded-lg px-3 py-2 text-[var(--ch-muted)]">
                No locked components tracked.
              </div>
            ) : (
              <div className="ch-card rounded-lg p-2.5 space-y-1.5 font-mono text-[11px]">
                {lockedComponents.slice(0, 6).map(([comp, lock]) => (
                  <div key={comp} className="flex items-center justify-between gap-2">
                    <span className="truncate">{comp}</span>
                    <span className="text-[var(--ch-muted)] shrink-0">
                      {lock.active_version || (lock.local_binary ? "local" : "unpinned")}
                      {lock.previous_version ? " (rollback ready)" : ""}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
