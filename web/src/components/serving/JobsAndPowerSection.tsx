import {
  Activity,
  ChevronDown,
  ChevronRight,
  Download,
  Gauge,
  Package,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import type { DownloadJob, SettingsConfig, UpdatesPayload } from "../../types/chassis";
import { fmtBytes, isActiveStatus, statusPillClass } from "../../utils/format";
import type { BenchmarkRunItem, EngineJobItem } from "./types";

export interface JobsAndPowerSectionProps {
  powerEnabled: boolean;
  settings: SettingsConfig | undefined;
  controlsOpen: boolean;
  onControlsOpenChange: (value: boolean) => void;
  switchingPower: string | null;
  controlMsg: string | null;
  onPowerSwitch: (profileId: string) => void | Promise<void>;
  jobsOpen: boolean;
  onJobsOpenChange: (value: boolean) => void;
  downloads: DownloadJob[];
  engineJobs: EngineJobItem[];
  benchRuns: BenchmarkRunItem[];
  updates: UpdatesPayload | null;
  loadingJobs: boolean;
  onRefreshData: () => void | Promise<void>;
}

export function JobsAndPowerSection({
  powerEnabled,
  settings,
  controlsOpen,
  onControlsOpenChange,
  switchingPower,
  controlMsg,
  onPowerSwitch,
  jobsOpen,
  onJobsOpenChange,
  downloads,
  engineJobs,
  benchRuns,
  updates,
  loadingJobs,
  onRefreshData,
}: JobsAndPowerSectionProps) {
  const activeDownloads = downloads.filter((d) => isActiveStatus(d.status));
  const activeEngineJobs = engineJobs.filter((j) => isActiveStatus(j.status));
  const activeBenchRuns = benchRuns.filter((r) => isActiveStatus(r.status));
  const totalActiveJobs = activeDownloads.length + activeEngineJobs.length + activeBenchRuns.length;
  const lockedComponents = Object.entries(updates?.upstream_lock?.components ?? {});

  return (
    <>
      {/* Collapsible Rig Controls (Power) — only rendered when power control is enabled */}
      {powerEnabled && settings && (
        <div className="border-t ch-divider pt-2.5 text-xs">
          <button
            type="button"
            onClick={() => onControlsOpenChange(!controlsOpen)}
            className="w-full flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)] hover:text-[var(--ch-fg)] cursor-pointer"
          >
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="h-3 w-3" /> Rig Controls (Power)
            </span>
            {controlsOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
          </button>

          {controlsOpen && (
            <div className="mt-2.5 space-y-2.5">
              <div className="space-y-1">
                <div className="text-[11px] text-[var(--ch-muted)]">Power Profile</div>
                <div className="flex flex-wrap gap-1 p-0.5 rounded-lg ch-surface">
                  {settings.power_profiles.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      disabled={switchingPower !== null}
                      onClick={() => onPowerSwitch(p.id)}
                      className={`flex-1 min-w-[64px] px-2 py-1 rounded-md text-[11px] transition cursor-pointer ${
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

              {controlMsg && <div className="text-[11px] text-[var(--ch-muted)]">{controlMsg}</div>}
            </div>
          )}
        </div>
      )}

      {/* Collapsible Background Jobs */}
      <div className="border-t ch-divider pt-2.5 text-xs">
        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => onJobsOpenChange(!jobsOpen)}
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
              onClick={onRefreshData}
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
    </>
  );
}
