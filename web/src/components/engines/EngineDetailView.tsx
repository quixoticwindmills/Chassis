import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ChevronRight,
  Download,
  ExternalLink,
  GitFork,
  RotateCcw,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { api } from "../../api/client";
import type {
  EngineInstallJob,
  EngineSummary,
  MatrixRow,
  ModelFamily,
  RunConfig,
  StagedCandidate,
  UpdatesPayload,
} from "../../types/chassis";
import {
  compatibleEnginesForFormat,
  computeEngineRelativePerf,
  fmtBytesGiB,
} from "../../utils/format";
import { formatDoctorCheck, tierBadgeClass } from "./helpers";

export interface EngineDetailViewProps {
  selectedEngineId: string;
  engineList: EngineSummary[];
  families: ModelFamily[];
  configs: RunConfig[];
  matrixRows: MatrixRow[];
  lockComponents: UpdatesPayload["upstream_lock"]["components"];
  routerMeta: {
    repo: string;
    github_url: string;
    releases_url: string;
  };
  doctorResults: Record<
    string,
    {
      ok: boolean;
      summary: string;
      checks: (string | Record<string, unknown>)[];
      remediation?: string | null;
    }
  >;
  installJobs: Record<string, EngineInstallJob>;
  startingInstall: string | null;
  runningDoctor: string | null;
  onSelectEngine: (component: string | null) => void;
  onOpenModelsForEngine: (component: string) => void;
  onOpenBenchmarksForEngine: (component: string) => void;
  onOpenVariant: (familyId: string, artifactId: string) => void;
  onInspectConfig: (configId: string) => void;
  onToast: (msg: string) => void;
  onRefreshAll: () => Promise<void>;
  onInstallEngine: (engineId: string) => void;
  onDoctor: (component: string) => void;
  onOpenForkModal: (engine: EngineSummary) => void;
  onPromote: (component: string, version: string) => void;
  onRollback: (component: string) => void;
  getStagedCandidate: (component: string) => StagedCandidate | null;
  forkModal: ReactNode;
}

export function EngineDetailView({
  selectedEngineId,
  engineList,
  families,
  configs,
  matrixRows,
  lockComponents,
  routerMeta,
  doctorResults,
  installJobs,
  startingInstall,
  runningDoctor,
  onSelectEngine,
  onOpenModelsForEngine,
  onOpenBenchmarksForEngine,
  onOpenVariant,
  onInspectConfig,
  onToast,
  onRefreshAll,
  onInstallEngine,
  onDoctor,
  onOpenForkModal,
  onPromote,
  onRollback,
  getStagedCandidate,
  forkModal,
}: EngineDetailViewProps) {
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
              onClick={() => onOpenForkModal(eng)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <GitFork className="w-3.5 h-3.5" />
              Fork
            </button>
          )}
          <button
            type="button"
            disabled={isInstalling}
            onClick={() => onInstallEngine(selectedEngineId)}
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
              onClick={() => onDoctor(selectedEngineId)}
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
                onClick={() => onPromote(selectedEngineId, stagedVer)}
                className="px-2.5 py-1 rounded-lg ch-btn-primary font-medium"
              >
                Promote {stagedVer}
                {stagedCandidate?.verdict ? ` (${stagedCandidate.verdict})` : ""}
              </button>
            )}
            {lock?.previous_version && (
              <button
                type="button"
                onClick={() => onRollback(selectedEngineId)}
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
                onClick={() => onInspectConfig(s.config_id)}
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

      {forkModal}
    </div>
  );
}
