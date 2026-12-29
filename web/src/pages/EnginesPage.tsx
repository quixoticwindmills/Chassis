import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ChevronRight,
  Download,
  ExternalLink,
  GitFork,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Stethoscope,
  X,
} from "lucide-react";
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
import {
  compatibleEnginesForFormat,
  computeEngineRelativePerf,
  fmtBytesGiB,
} from "../utils/format";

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
  onInspectConfig: (configId: string, tab: "overview" | "modify") => void;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

function tierBadgeClass(tier: string): string {
  if (tier === "core") return "ch-pill-ok";
  if (tier === "user") return "ch-pill-warn";
  return "ch-surface text-[var(--ch-muted)]";
}

function formatDoctorCheck(c: string | Record<string, unknown>): string {
  if (typeof c === "string") return c;
  const name = String(c.name ?? c.check ?? "check");
  const passed = c.passed === true ? "PASS" : c.passed === false ? "FAIL" : "";
  const detail = c.detail ?? c.message ?? "";
  return [passed, name, detail ? String(detail) : ""].filter(Boolean).join(" · ");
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

  const [assessOpen, setAssessOpen] = useState(false);
  const [assessVersion, setAssessVersion] = useState("");
  const [assessSource, setAssessSource] = useState("");
  const [assessRelpath, setAssessRelpath] = useState("");
  const [assessSha, setAssessSha] = useState("");
  const [assessing, setAssessing] = useState(false);
  const [assessResult, setAssessResult] = useState<{
    verdict: string;
    warnings: string[];
    errors: string[];
  } | null>(null);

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
    return other ? { component, version: other } : null;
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

  // ==================== LEVEL 2: ENGINE DETAIL PAGE ====================
  if (selectedEngineId) {
    const isRouter = selectedEngineId === "llama-swap";
    const eng = engineList.find((a) => a.id === selectedEngineId);
    const lock = lockComponents[selectedEngineId];
    const stagedCandidate = getStagedCandidate(selectedEngineId);
    const stagedVer = stagedCandidate?.version ?? null;
    const installJob = installJobs[selectedEngineId] ?? null;
    const isInstalling =
      startingInstall === selectedEngineId ||
      installJob?.status === "queued" ||
      installJob?.status === "running";
    const perf = !isRouter
      ? computeEngineRelativePerf(selectedEngineId, matrixRows, families)
      : null;
    const doc = doctorResults[selectedEngineId];
    const githubUrl = isRouter ? routerMeta.github_url : eng?.github_url;
    const releasesUrl = isRouter ? routerMeta.releases_url : eng?.releases_url;

    const assocVariants = !isRouter
      ? families.flatMap((fam) =>
          fam.variants
            .filter((v) => compatibleEnginesForFormat(v.format, engineList).includes(selectedEngineId))
            .map((v) => ({ family: fam, variant: v })),
        )
      : [];
    const assocConfigs = !isRouter
      ? configs.filter((s) => s.engine_component === selectedEngineId)
      : configs;

    return (
      <div className="space-y-6">
        {/* Breadcrumb & Header */}
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-[var(--ch-muted)]">
              <button
                type="button"
                onClick={() => onSelectEngine(null)}
                className="underline hover:text-[var(--ch-fg)]"
              >
                Engines
              </button>
              <ChevronRight className="w-3.5 h-3.5" />
              {eng && (
                <>
                  <span>{eng.family}</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </>
              )}
              <span className="text-[var(--ch-fg)] font-medium">{selectedEngineId}</span>
            </div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-xl font-semibold tracking-tight">
                {eng?.display_name || selectedEngineId}
              </h1>
              <span className="px-2 py-0.5 rounded font-mono text-xs ch-surface">
                {lock?.active_version || eng?.active_version || (lock?.local_binary || eng?.local_binary ? "local" : "not pinned")}
              </span>
              {eng && (
                <>
                  <span className={`px-2 py-0.5 rounded-full text-xs font-medium ${tierBadgeClass(eng.tier)}`}>
                    {eng.tier}
                  </span>
                  {eng.extends && (
                    <span className="px-2 py-0.5 rounded font-mono text-xs ch-surface text-[var(--ch-muted)]">
                      extends {eng.extends}
                    </span>
                  )}
                  <span
                    className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                      eng.matches_hardware ? "ch-pill-ok" : "ch-pill-warn"
                    }`}
                  >
                    {eng.matches_hardware ? "Matched to Rig" : "Hardware Mismatch"}
                  </span>
                </>
              )}
            </div>
            {eng?.description && (
              <p className="text-xs text-[var(--ch-muted)]">{eng.description}</p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {githubUrl && (
              <a
                href={githubUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg ch-btn"
              >
                GitHub <ExternalLink className="w-3 h-3" />
              </a>
            )}
            {releasesUrl && (
              <a
                href={releasesUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg ch-btn"
              >
                Releases <ExternalLink className="w-3 h-3" />
              </a>
            )}
            {!isRouter && eng && (
              <button
                type="button"
                onClick={() => openForkModal(eng)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <GitFork className="w-3.5 h-3.5" />
                Fork
              </button>
            )}
            <button
              type="button"
              disabled={isInstalling}
              onClick={() => handleInstallEngine(selectedEngineId)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn font-medium"
            >
              <Download className={`w-3.5 h-3.5 ${isInstalling ? "animate-bounce" : ""}`} />
              {isInstalling
                ? "Provisioning..."
                : lock?.active_version || lock?.local_binary || eng?.installed
                  ? "Reinstall / Provision"
                  : "Install / Provision"}
            </button>
            {!isRouter && (
              <button
                type="button"
                disabled={runningDoctor === selectedEngineId}
                onClick={() => handleDoctor(selectedEngineId)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
              >
                <Stethoscope className="w-3.5 h-3.5" />
                {runningDoctor === selectedEngineId ? "Running Doctor..." : "Run Doctor"}
              </button>
            )}
          </div>
        </div>

        {/* Prereq Warnings */}
        {eng && eng.prereq_warnings.length > 0 && (
          <div className="ch-card rounded-xl p-3.5 text-xs space-y-1 border ch-divider">
            <div className="flex items-center gap-1.5 font-semibold text-[var(--ch-warn)]">
              <AlertTriangle className="w-4 h-4" />
              Runtime Prerequisite Warnings
            </div>
            <ul className="list-disc pl-5 text-[var(--ch-muted)] space-y-0.5">
              {eng.prereq_warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Active or Recent Provisioning Job */}
        {installJob && (
          <div className="ch-card rounded-xl p-4 space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold">
                <span>Provisioning Job</span>
                <span className="font-mono text-[var(--ch-muted)]">{installJob.job_id}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                    installJob.status === "done"
                      ? "ch-pill-ok"
                      : installJob.status === "failed"
                        ? "ch-pill-err"
                        : "ch-pill-warn"
                  }`}
                >
                  {installJob.status}
                </span>
              </div>
              {installJob.stage && (
                <span className="text-[var(--ch-muted)] font-mono truncate max-w-md">
                  {installJob.stage}
                </span>
              )}
            </div>
            {installJob.error && <div className="text-red-400 font-mono">{installJob.error}</div>}
            {installJob.logs && installJob.logs.length > 0 && (
              <pre className="p-2.5 rounded-lg ch-surface font-mono text-[11px] max-h-40 overflow-auto whitespace-pre-wrap">
                {installJob.logs.slice(-25).join("\n")}
              </pre>
            )}
          </div>
        )}

        {/* Status, Update, & Perf Summary */}
        {assessOpen && (
          <div className="ch-card rounded-xl p-4 space-y-3 text-xs">
            <div className="font-semibold">Stage &amp; Assess Candidate Release ({selectedEngineId})</div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <input
                type="text"
                placeholder="Candidate version (e.g. v0.9.4)"
                value={assessVersion}
                onChange={(e) => setAssessVersion(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
              <input
                type="text"
                placeholder="Binary relpath (e.g. bin/llama-server)"
                value={assessRelpath}
                onChange={(e) => setAssessRelpath(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
              <input
                type="text"
                placeholder="Release URL or local archive path"
                value={assessSource}
                onChange={(e) => setAssessSource(e.target.value)}
                className="sm:col-span-2 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
              <input
                type="text"
                placeholder="Expected SHA-256 (optional)"
                value={assessSha}
                onChange={(e) => setAssessSha(e.target.value)}
                className="sm:col-span-2 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={assessing || !assessVersion.trim() || !assessSource.trim() || !assessRelpath.trim()}
                onClick={async () => {
                  setAssessing(true);
                  try {
                    const res = await api.assessUpdate(selectedEngineId, {
                      candidate_version: assessVersion.trim(),
                      source: assessSource.trim(),
                      binary_relpath: assessRelpath.trim(),
                      expected_sha256: assessSha.trim() || null,
                    });
                    setAssessResult({
                      verdict: res.verdict,
                      warnings: res.warnings,
                      errors: res.errors,
                    });
                    onToast(`Assessment verdict: ${res.verdict.toUpperCase()}`);
                    await onRefreshAll();
                  } catch (err) {
                    onToast(`Assessment failed: ${err instanceof Error ? err.message : String(err)}`);
                  } finally {
                    setAssessing(false);
                  }
                }}
                className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
              >
                {assessing ? "Assessing..." : "Run Assessment"}
              </button>
              <button
                type="button"
                onClick={() => setAssessOpen(false)}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Close
              </button>
            </div>
            {assessResult && (
              <div className="p-2.5 rounded-lg ch-surface space-y-1 font-mono">
                <div>Verdict: {assessResult.verdict.toUpperCase()}</div>
                {assessResult.warnings.map((w, i) => (
                  <div key={`w-${i}`} className="text-amber-400">
                    WARN: {w}
                  </div>
                ))}
                {assessResult.errors.map((e, i) => (
                  <div key={`e-${i}`} className="text-red-400">
                    ERR: {e}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 text-xs">
          <div className="ch-card rounded-xl p-4 space-y-2">
            <div className="font-semibold">Version &amp; Rollback</div>
            <div className="font-mono text-[var(--ch-muted)]">
              Active: {lock?.active_version ?? eng?.active_version ?? "—"}
              <br />
              Previous: {lock?.previous_version ?? "—"}
            </div>
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={() => {
                  setAssessResult(null);
                  setAssessOpen((v) => !v);
                }}
                className="px-2.5 py-1 rounded-lg ch-btn font-medium"
              >
                Assess Candidate
              </button>
              {stagedVer && (
                <button
                  type="button"
                  onClick={() => handlePromote(selectedEngineId, stagedVer)}
                  className="px-2.5 py-1 rounded-lg ch-btn-primary font-medium"
                >
                  Promote {stagedVer}
                  {stagedCandidate?.verdict ? ` (${stagedCandidate.verdict})` : ""}
                </button>
              )}
              {lock?.previous_version && (
                <button
                  type="button"
                  onClick={() => handleRollback(selectedEngineId)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ch-btn"
                >
                  <RotateCcw className="w-3 h-3" />
                  Rollback
                </button>
              )}
            </div>
          </div>

          <div className="ch-card rounded-xl p-4 space-y-2">
            <div className="font-semibold">Capabilities</div>
            {eng ? (
              <div className="space-y-1 text-[var(--ch-muted)]">
                <div>
                  Formats: <code>{eng.supported_formats.join(", ") || "—"}</code>
                </div>
                <div>
                  Protocols: <code>{eng.protocols.join(", ")}</code>
                </div>
                <div>
                  KV Default: <code>{eng.memory?.kv_default ?? "q8_0"}</code> · LoRA:{" "}
                  <code>{eng.lora_capability}</code>
                </div>
                <div>
                  Family: <code>{eng.family}</code> · Variant: <code>{eng.variant}</code>
                </div>
              </div>
            ) : (
              <div className="text-[var(--ch-muted)]">
                Decoupled sibling router managing VRAM/RAM capacity pools, Role profiles, and
                zero-hop streaming.
              </div>
            )}
          </div>

          <div className="ch-card rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold">Rig Performance</span>
              {!isRouter && (
                <button
                  type="button"
                  onClick={() => onOpenBenchmarksForEngine(selectedEngineId)}
                  className="underline"
                  style={{ color: "var(--ch-accent)" }}
                >
                  Benchmarks →
                </button>
              )}
            </div>
            {perf ? (
              <>
                <div className="font-medium tnum">{perf.headline}</div>
                <div className="text-[var(--ch-muted)] tnum">{perf.secondary}</div>
              </>
            ) : (
              <div className="text-[var(--ch-muted)]">Zero-hop HTTP/SSE routing overhead &lt;1ms.</div>
            )}
          </div>
        </div>

        {/* Doctor Output */}
        {doc && (
          <div className="ch-card rounded-xl p-4 space-y-2 text-xs">
            <div className="flex items-center gap-2 font-semibold">
              <ShieldCheck
                className="w-4 h-4"
                style={{ color: doc.ok ? "var(--ch-success)" : "var(--ch-warn)" }}
              />
              <span>Doctor: {doc.summary}</span>
            </div>
            {doc.checks.length > 0 && (
              <ul className="list-disc pl-5 space-y-0.5 text-[var(--ch-muted)] font-mono">
                {doc.checks.map((c, i) => (
                  <li key={i}>{formatDoctorCheck(c)}</li>
                ))}
              </ul>
            )}
            {doc.remediation && (
              <div className="text-[var(--ch-warn)]">{doc.remediation}</div>
            )}
          </div>
        )}

        {/* Associated Models Table */}
        {!isRouter && (
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">
                Compatible Models in Chassis ({assocVariants.length})
              </h2>
              <button
                type="button"
                onClick={() => onOpenModelsForEngine(selectedEngineId)}
                className="text-xs underline"
                style={{ color: "var(--ch-accent)" }}
              >
                Open in Models →
              </button>
            </div>
            {assocVariants.length === 0 ? (
              <div className="ch-surface rounded-xl p-5 text-xs text-center text-[var(--ch-muted)]">
                No indexed model variants match this engine format yet.
              </div>
            ) : (
              <div className="ch-card rounded-xl overflow-hidden">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr
                      className="border-b ch-divider text-[var(--ch-muted)]"
                      style={{ backgroundColor: "var(--ch-surface)" }}
                    >
                      <th className="px-4 py-2.5">Model Family</th>
                      <th className="px-3 py-2.5">Quant / Variant</th>
                      <th className="px-3 py-2.5 text-right">Size</th>
                      <th className="px-4 py-2.5 text-right">Configs Using Engine</th>
                    </tr>
                  </thead>
                  <tbody>
                    {assocVariants.map(({ family, variant }) => {
                      const usedCount = assocConfigs.filter(
                        (s) => s.artifact_id === variant.artifact_id,
                      ).length;
                      return (
                        <tr
                          key={variant.artifact_id}
                          onClick={() => onOpenVariant(family.family_id, variant.artifact_id)}
                          className="matrix-row cursor-pointer"
                        >
                          <td className="px-4 py-2.5 font-semibold">{family.name}</td>
                          <td className="px-3 py-2.5 font-mono">{variant.quant || variant.name}</td>
                          <td className="px-3 py-2.5 text-right font-mono tnum">
                            {fmtBytesGiB(variant.size_bytes)} GB
                          </td>
                          <td className="px-4 py-2.5 text-right font-mono tnum">{usedCount}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {/* Associated Configs */}
        {assocConfigs.length > 0 && (
          <section className="space-y-2.5">
            <h2 className="text-sm font-semibold">Configs ({assocConfigs.length})</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
              {assocConfigs.map((s) => (
                <button
                  key={s.config_id}
                  type="button"
                  onClick={() => onInspectConfig(s.config_id, "overview")}
                  className="ch-card ch-card-interactive rounded-xl p-3.5 text-left flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-semibold truncate">{s.display_name || s.config_id}</div>
                    <div className="font-mono text-[var(--ch-muted)] mt-0.5">{s.config_id}</div>
                  </div>
                  <ChevronRight className="w-4 h-4 text-[var(--ch-muted)] shrink-0" />
                </button>
              ))}
            </div>
          </section>
        )}

        {renderForkModal()}
      </div>
    );
  }

  // ==================== LEVEL 1: FAMILY → VARIANTS ENGINES HOME ====================
  const byFamily = new Map<string, EngineSummary[]>();
  for (const eng of engineList) {
    const list = byFamily.get(eng.family) ?? [];
    list.push(eng);
    byFamily.set(eng.family, list);
  }
  const familyEntries = [...byFamily.entries()].sort(([a], [b]) => a.localeCompare(b));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Engines</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Router &amp; declarative engine manifests grouped by family. Fork any variant into{" "}
            <code>config/engines.d/</code> to customize without editing Chassis.
          </p>
        </div>
        <button
          type="button"
          disabled={reloading}
          onClick={handleReload}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs ch-btn"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${reloading ? "animate-spin" : ""}`} />
          {reloading ? "Reloading..." : "Reload engines.d/"}
        </button>
      </div>

      {/* Router Overview Card */}
      <div
        role="button"
        tabIndex={0}
        onClick={() => onSelectEngine("llama-swap")}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelectEngine("llama-swap");
          }
        }}
        className="ch-card ch-card-interactive rounded-xl p-4 cursor-pointer flex flex-wrap items-center justify-between gap-4"
      >
        <div className="space-y-1">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-semibold text-sm">llama-swap</span>
            <span className="font-mono text-xs px-2 py-0.5 rounded ch-surface">
              {routerLock?.active_version || "sibling router"}
            </span>
            <span className="px-2 py-0.5 rounded-full text-xs ch-pill-ok">Router</span>
          </div>
          <div className="text-xs text-[var(--ch-muted)]">
            Decoupled sibling inference router · capacity pools &amp; Role profiles
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <a
            href={routerMeta.github_url}
            target="_blank"
            rel="noreferrer"
            onClick={(e) => e.stopPropagation()}
            className="inline-flex items-center gap-1 text-[var(--ch-muted)] hover:text-[var(--ch-accent)]"
          >
            GitHub <ExternalLink className="w-3 h-3" />
          </a>
          <ChevronRight className="w-4 h-4 text-[var(--ch-muted)]" />
        </div>
      </div>

      {/* Family → Variants Groups */}
      <div className="space-y-5">
        {familyEntries.map(([familyName, variants]) => (
          <section key={familyName} className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold tracking-tight flex items-center gap-2">
                <span>{familyName}</span>
                <span className="text-xs font-normal text-[var(--ch-muted)]">
                  ({variants.length} variant{variants.length === 1 ? "" : "s"})
                </span>
              </h2>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {variants.map((eng) => {
                const lock = lockComponents[eng.id];
                const staged = getStagedCandidate(eng.id);
                const perf = computeEngineRelativePerf(eng.id, matrixRows, families);
                const compatQuants = families.reduce(
                  (acc, f) =>
                    acc +
                    f.variants.filter((v) =>
                      compatibleEnginesForFormat(v.format, engineList).includes(eng.id),
                    ).length,
                  0,
                );
                const cfgCount = configs.filter((s) => s.engine_component === eng.id).length;

                return (
                  <div
                    key={eng.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectEngine(eng.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectEngine(eng.id);
                      }
                    }}
                    className="ch-card ch-card-interactive rounded-xl p-4 cursor-pointer flex flex-col justify-between gap-3.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="space-y-1 min-w-0">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <h3 className="font-semibold text-sm truncate">
                            {eng.display_name || eng.id}
                          </h3>
                          <span className="font-mono text-xs px-2 py-0.5 rounded ch-surface">
                            {lock?.active_version || eng.active_version || (lock?.local_binary || eng.local_binary ? "local" : "available")}
                          </span>
                          <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${tierBadgeClass(eng.tier)}`}>
                            {eng.tier}
                          </span>
                          {eng.extends && (
                            <span className="px-2 py-0.5 rounded font-mono text-[11px] ch-surface text-[var(--ch-muted)]">
                              extends {eng.extends}
                            </span>
                          )}
                          {perf.badge && (
                            <span
                              className="px-2 py-0.5 rounded-full text-xs font-medium"
                              style={{
                                backgroundColor: "color-mix(in srgb, var(--ch-accent) 16%, transparent)",
                                color: "var(--ch-accent)",
                              }}
                            >
                              ★ {perf.badge}
                            </span>
                          )}
                          {staged && (
                            <span className="px-2 py-0.5 rounded-full text-xs font-medium ch-pill-ok">
                              Staged: {staged.version}
                              {staged.verdict ? ` · ${staged.verdict}` : ""}
                            </span>
                          )}
                        </div>
                        <div className="text-xs text-[var(--ch-muted)] flex flex-wrap items-center gap-1.5">
                          <span className="font-mono">{eng.id}</span>
                          <span>·</span>
                          <span>{eng.matches_hardware ? "Matched to rig" : "Other GPU arch"}</span>
                          <span>·</span>
                          <span>{eng.supported_formats.join(", ") || "—"}</span>
                        </div>
                        {eng.prereq_warnings.length > 0 && (
                          <div className="flex items-center gap-1 text-[11px] text-[var(--ch-warn)] pt-0.5">
                            <AlertTriangle className="w-3 h-3 shrink-0" />
                            <span className="truncate">{eng.prereq_warnings[0]}</span>
                          </div>
                        )}
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            openForkModal(eng);
                          }}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded ch-btn text-xs"
                          title={`Fork ${eng.id} into engines.d/`}
                        >
                          <GitFork className="w-3 h-3" />
                          Fork
                        </button>
                        {eng.github_url && (
                          <a
                            href={eng.github_url}
                            target="_blank"
                            rel="noreferrer"
                            onClick={(e) => e.stopPropagation()}
                            className="inline-flex items-center gap-1 text-xs text-[var(--ch-muted)] hover:text-[var(--ch-accent)]"
                            title="Open GitHub repository"
                          >
                            <ExternalLink className="w-3 h-3" />
                          </a>
                        )}
                      </div>
                    </div>

                    <div className="pt-2.5 border-t ch-divider flex items-center justify-between gap-3 text-xs tnum">
                      <div className="min-w-0">
                        <div className="font-medium truncate">{perf.headline}</div>
                        <div className="text-[var(--ch-muted)] mt-0.5">
                          {compatQuants} quant{compatQuants === 1 ? "" : "s"} · {cfgCount} config
                          {cfgCount === 1 ? "" : "s"} · {eng.protocols.join(" / ")}
                        </div>
                      </div>
                      <ChevronRight className="w-4 h-4 text-[var(--ch-muted)] shrink-0" />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>

      {renderForkModal()}
    </div>
  );
}
