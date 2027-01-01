import { useEffect, useState } from "react";
import { GitFork, X } from "lucide-react";
import { api } from "../api/client";
import type {
  EngineInstallJob,
  EngineSummary,
  MatrixRow,
  ModelFamily,
  RunConfig,
  StagedCandidate,
  UpdatesPayload,
} from "../types/chassis";
import { EngineCatalogView } from "../components/engines/EngineCatalogView";
import { EngineDetailView } from "../components/engines/EngineDetailView";

interface EnginesPageProps {
  updates: UpdatesPayload | null;
  engines: EngineSummary[];
  families: ModelFamily[];
  configs: RunConfig[];
  matrixRows: MatrixRow[];
  selectedEngineId: string | null;
  onSelectEngine: (component: string | null) => void;
  onOpenModelsForEngine: (component: string) => void;
  onOpenBenchmarksForEngine: (component: string) => void;
  onOpenVariant: (familyId: string, artifactId: string) => void;
  onInspectConfig: (configId: string) => void;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function EnginesPage({
  updates,
  engines,
  families,
  configs,
  matrixRows,
  selectedEngineId,
  onSelectEngine,
  onOpenModelsForEngine,
  onOpenBenchmarksForEngine,
  onOpenVariant,
  onInspectConfig,
  onRefreshAll,
  onToast,
}: EnginesPageProps) {
  const [doctorResults, setDoctorResults] = useState<
    Record<
      string,
      {
        ok: boolean;
        summary: string;
        checks: (string | Record<string, unknown>)[];
        remediation?: string | null;
      }
    >
  >({});
  const [runningDoctor, setRunningDoctor] = useState<string | null>(null);
  const [reloading, setReloading] = useState(false);

  const [forkTargetId, setForkTargetId] = useState<string | null>(null);
  const [forkVariant, setForkVariant] = useState("");
  const [forkDisplayName, setForkDisplayName] = useState("");
  const [forkDescription, setForkDescription] = useState("");
  const [forkRepo, setForkRepo] = useState("");
  const [forking, setForking] = useState(false);


  const [installJobs, setInstallJobs] = useState<Record<string, EngineInstallJob>>({});
  const [startingInstall, setStartingInstall] = useState<string | null>(null);

  // Poll any active install jobs (queued/running) for live stage + log streaming
  const activeJobIdsKey = Object.values(installJobs)
    .filter((j) => j.status === "queued" || j.status === "running")
    .map((j) => j.job_id)
    .sort()
    .join(",");

  useEffect(() => {
    if (!activeJobIdsKey) return;
    let cancelled = false;
    const ids = activeJobIdsKey.split(",").filter(Boolean);
    const timer = window.setInterval(async () => {
      let anyFinished = false;
      for (const id of ids) {
        try {
          const updated = await api.getEngineJob(id);
          if (cancelled) return;
          setInstallJobs((prev) => ({ ...prev, [updated.engine_id]: updated }));
          if (updated.status !== "queued" && updated.status !== "running") {
            anyFinished = true;
            onToast(
              `${updated.engine_id} install ${updated.status}${updated.error ? `: ${updated.error}` : ""}`,
            );
          }
        } catch {
          // ignore transient poll errors
        }
      }
      if (anyFinished && !cancelled) {
        await onRefreshAll();
      }
    }, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobIdsKey, onRefreshAll, onToast]);

  const handleInstallEngine = async (engineId: string) => {
    setStartingInstall(engineId);
    try {
      const job = await api.installEngine(engineId);
      setInstallJobs((prev) => ({ ...prev, [engineId]: job }));
      onToast(`Queued install for ${engineId} (${job.job_id})`);
    } catch (err) {
      onToast(`Install failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setStartingInstall(null);
    }
  };

  const lockComponents = updates?.upstream_lock.components ?? {};
  const routerLock = lockComponents["llama-swap"];
  const routerMeta = updates?.router_meta ?? {
    repo: "mostlygeek/llama-swap",
    github_url: "https://github.com/mostlygeek/llama-swap",
    releases_url: "https://github.com/mostlygeek/llama-swap/releases",
  };

  // Fallback synthesis only if /api/v1/engines hasn't loaded yet
  const engineList: EngineSummary[] =
    engines.length > 0
      ? engines
      : (updates?.adapters ?? []).map((a) => ({
          id: a.component,
          component: a.component,
          family: a.family,
          variant: a.variant,
          display_name: a.component,
          description: "",
          tier: "specialized",
          extends: null,
          default_on_match: false,
          priority: 0,
          supported_formats: a.supported_formats ?? [],
          accepts: [],
          protocols: a.protocols,
          check_endpoint: "/health",
          startup_timeout_s: 120,
          lora_capability: a.lora_capability,
          lora_routing_mode: "none",
          hardware: {},
          runtime_prereqs: {},
          memory: {
            kv_default: "q8_0",
            kv_aliases: {},
            kv_bits_per_element: {},
            supports_asymmetric_kv: true,
            offload_strategies: ["vram_only"],
          },
          tuning_knobs: [],
          matches_hardware: a.matches_hardware,
          prereq_warnings: [],
          installed: Boolean(lockComponents[a.component]?.active_version || lockComponents[a.component]?.local_binary),
          active_version: lockComponents[a.component]?.active_version ?? null,
          local_binary: lockComponents[a.component]?.local_binary ?? null,
          sources: [],
          repo: a.repo,
          github_url: a.github_url,
          releases_url: a.releases_url,
        }));

  const handleDoctor = async (component: string) => {
    setRunningDoctor(component);
    try {
      const res = await api.runEngineDoctor(component);
      setDoctorResults((prev) => ({ ...prev, [component]: res }));
      onToast(`${component} doctor: ${res.ok ? "PASS" : "CHECK REQUIRED"}`);
    } catch (err) {
      onToast(`Doctor failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRunningDoctor(null);
    }
  };

  const handleReload = async () => {
    setReloading(true);
    try {
      const res = await api.reloadEngines();
      await onRefreshAll();
      onToast(`Reloaded ${res.count} engine manifest(s) from engines.d/`);
    } catch (err) {
      onToast(`Reload failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setReloading(false);
    }
  };

  const openForkModal = (engine: EngineSummary) => {
    setForkTargetId(engine.id);
    setForkVariant(`${engine.variant}-custom`);
    setForkDisplayName(`${engine.display_name} (Custom)`);
    setForkDescription(`Custom fork of ${engine.id}`);
    setForkRepo(engine.repo ?? "");
  };

  const handleForkSubmit = async () => {
    if (!forkTargetId || !forkVariant.trim()) return;
    setForking(true);
    try {
      const res = await api.forkEngine(forkTargetId, {
        new_variant: forkVariant.trim(),
        display_name: forkDisplayName.trim() || undefined,
        description: forkDescription.trim() || undefined,
        repo: forkRepo.trim() || undefined,
      });
      await onRefreshAll();
      setForkTargetId(null);
      onSelectEngine(res.id);
      onToast(`Forked ${res.id} into engines.d/`);
    } catch (err) {
      onToast(`Fork failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setForking(false);
    }
  };

  const handlePromote = async (component: string, version: string) => {
    try {
      await api.promoteUpdate(component, version);
      await onRefreshAll();
      onToast(`Promoted ${component} to ${version}`);
    } catch (err) {
      onToast(`Promote failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRollback = async (component: string) => {
    try {
      await api.rollbackUpdate(component);
      await onRefreshAll();
      onToast(`Rolled back ${component} to previous version`);
    } catch (err) {
      onToast(`Rollback failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const getStagedCandidate = (component: string): StagedCandidate | null => {
    const stagedList = updates?.staged_candidates?.[component];
    if (stagedList && stagedList.length > 0) {
      const lock = lockComponents[component];
      const fresh =
        stagedList.find((c) => c.version !== lock?.active_version) ?? stagedList[0];
      if (fresh) return fresh;
    }
    const lock = lockComponents[component];
    if (!lock?.versions) return null;
    const versions = Object.keys(lock.versions);
    const other = versions.find((v) => v !== lock.active_version && v !== lock.previous_version);
    return other ? { component, version: other, assessed_at: null, binary_path: null } : null;
  };

  const renderForkModal = () =>
    forkTargetId ? (
      <div
        className="fixed inset-0 z-50 flex items-center justify-center p-4"
        style={{ backgroundColor: "rgba(0,0,0,0.52)" }}
        onClick={(e) => {
          if (e.target === e.currentTarget) setForkTargetId(null);
        }}
      >
        <div
          className="w-full max-w-md rounded-xl border ch-divider p-5 space-y-4 text-xs"
          style={{ backgroundColor: "var(--ch-bg)" }}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold flex items-center gap-2">
              <GitFork className="w-4 h-4 text-[var(--ch-accent)]" />
              Fork Engine Manifest
            </h2>
            <button
              type="button"
              onClick={() => setForkTargetId(null)}
              className="p-1.5 rounded-lg ch-btn"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <p className="text-[var(--ch-muted)]">
            Creates a user manifest in <code>config/engines.d/</code> extending{" "}
            <code>{forkTargetId}</code>.
          </p>
          <div className="space-y-2.5">
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">New Variant Name</span>
              <input
                type="text"
                value={forkVariant}
                onChange={(e) => setForkVariant(e.target.value)}
                placeholder="my-fork"
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Display Name</span>
              <input
                type="text"
                value={forkDisplayName}
                onChange={(e) => setForkDisplayName(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Description</span>
              <input
                type="text"
                value={forkDescription}
                onChange={(e) => setForkDescription(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">GitHub Repo (optional)</span>
              <input
                type="text"
                value={forkRepo}
                onChange={(e) => setForkRepo(e.target.value)}
                placeholder="owner/repo"
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setForkTargetId(null)}
              className="px-3 py-1.5 rounded-lg ch-btn"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={forking || !forkVariant.trim()}
              onClick={handleForkSubmit}
              className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
            >
              {forking ? "Forking..." : "Create Fork"}
            </button>
          </div>
        </div>
      </div>
    ) : null;


  const forkModal = renderForkModal();

  if (selectedEngineId) {
    return (
      <EngineDetailView
        key={selectedEngineId}
        selectedEngineId={selectedEngineId}
        engineList={engineList}
        families={families}
        configs={configs}
        matrixRows={matrixRows}
        lockComponents={lockComponents}
        routerMeta={routerMeta}
        doctorResults={doctorResults}
        installJobs={installJobs}
        startingInstall={startingInstall}
        runningDoctor={runningDoctor}
        onSelectEngine={onSelectEngine}
        onOpenModelsForEngine={onOpenModelsForEngine}
        onOpenBenchmarksForEngine={onOpenBenchmarksForEngine}
        onOpenVariant={onOpenVariant}
        onInspectConfig={onInspectConfig}
        onToast={onToast}
        onRefreshAll={onRefreshAll}
        onInstallEngine={handleInstallEngine}
        onDoctor={handleDoctor}
        onOpenForkModal={openForkModal}
        onPromote={handlePromote}
        onRollback={handleRollback}
        getStagedCandidate={getStagedCandidate}
        forkModal={forkModal}
      />
    );
  }

  return (
    <EngineCatalogView
      engineList={engineList}
      families={families}
      configs={configs}
      matrixRows={matrixRows}
      lockComponents={lockComponents}
      routerLock={routerLock}
      routerMeta={routerMeta}
      reloading={reloading}
      onSelectEngine={onSelectEngine}
      onOpenForkModal={openForkModal}
      onReload={handleReload}
      getStagedCandidate={getStagedCandidate}
      forkModal={forkModal}
    />
  );
}
