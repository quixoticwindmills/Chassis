import { useState } from "react";
import {
  ChevronRight,
  ExternalLink,
  RotateCcw,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { api } from "../api/client";
import type {
  AdapterMeta,
  MatrixRow,
  ModelFamily,
  SlotConfig,
  UpdatesPayload,
} from "../types/chassis";
import {
  compatibleEnginesForFormat,
  computeEngineRelativePerf,
  fmtBytesGiB,
} from "../utils/format";

interface EnginesPageProps {
  updates: UpdatesPayload | null;
  families: ModelFamily[];
  slots: SlotConfig[];
  matrixRows: MatrixRow[];
  selectedEngineId: string | null;
  onSelectEngine: (component: string | null) => void;
  onOpenModelsForEngine: (component: string) => void;
  onOpenBenchmarksForEngine: (component: string) => void;
  onOpenVariant: (familyId: string, artifactId: string) => void;
  onInspectSlot: (slotId: string, tab: "overview" | "modify") => void;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function EnginesPage({
  updates,
  families,
  slots,
  matrixRows,
  selectedEngineId,
  onSelectEngine,
  onOpenModelsForEngine,
  onOpenBenchmarksForEngine,
  onOpenVariant,
  onInspectSlot,
  onRefreshAll,
  onToast,
}: EnginesPageProps) {
  const [doctorResults, setDoctorResults] = useState<
    Record<string, { ok: boolean; summary: string; checks: string[]; remediation?: string | null }>
  >({});
  const [runningDoctor, setRunningDoctor] = useState<string | null>(null);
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

  const lockComponents = updates?.upstream_lock.components ?? {};
  const routerLock = lockComponents["llama-swap"];
  const routerMeta = updates?.router_meta ?? {
    repo: "mostlygeek/llama-swap",
    github_url: "https://github.com/mostlygeek/llama-swap",
    releases_url: "https://github.com/mostlygeek/llama-swap/releases",
  };
  const adapters: AdapterMeta[] = updates?.adapters ?? [];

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

  const getStagedCandidate = (component: string): string | null => {
    const lock = lockComponents[component];
    if (!lock?.versions) return null;
    const versions = Object.keys(lock.versions);
    const other = versions.find((v) => v !== lock.active_version && v !== lock.previous_version);
    return other ?? null;
  };

  // ==================== LEVEL 2: ENGINE DETAIL PAGE ====================
  if (selectedEngineId) {
    const isRouter = selectedEngineId === "llama-swap";
    const adapter = adapters.find((a) => a.component === selectedEngineId);
    const lock = lockComponents[selectedEngineId];
    const stagedVer = getStagedCandidate(selectedEngineId);
    const perf = !isRouter
      ? computeEngineRelativePerf(selectedEngineId, matrixRows, families)
      : null;
    const doc = doctorResults[selectedEngineId];
    const githubUrl = isRouter ? routerMeta.github_url : adapter?.github_url;
    const releasesUrl = isRouter ? routerMeta.releases_url : adapter?.releases_url;

    const assocVariants = !isRouter
      ? families.flatMap((fam) =>
          fam.variants
            .filter((v) => compatibleEnginesForFormat(v.format, updates?.adapters).includes(selectedEngineId))
            .map((v) => ({ family: fam, variant: v })),
        )
      : [];
    const assocSlots = !isRouter
      ? slots.filter((s) => s.engine_component === selectedEngineId)
      : slots;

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
              <span className="text-[var(--ch-fg)] font-medium">{selectedEngineId}</span>
            </div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-xl font-semibold tracking-tight">{selectedEngineId}</h1>
              <span className="px-2 py-0.5 rounded font-mono text-xs ch-surface">
                {lock?.active_version || (lock?.local_binary ? "local" : "not pinned")}
              </span>
              {adapter && (
                <span
                  className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                    adapter.matches_hardware ? "ch-pill-ok" : "ch-pill-warn"
                  }`}
                >
                  {adapter.matches_hardware ? "Matched to Rig" : "Hardware Mismatch"}
                </span>
              )}
            </div>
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
              Active: {lock?.active_version ?? "—"}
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
            {adapter ? (
              <div className="space-y-1 text-[var(--ch-muted)]">
                <div>
                  Protocols: <code>{adapter.protocols.join(", ")}</code>
                </div>
                <div>
                  LoRA Support: <code>{adapter.lora_capability}</code>
                </div>
                <div>
                  Family: <code>{adapter.family}</code> · Variant: <code>{adapter.variant}</code>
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
                  <li key={i}>{c}</li>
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
                      const usedCount = assocSlots.filter(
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

        {/* Associated Launch Configs */}
        {assocSlots.length > 0 && (
          <section className="space-y-2.5">
            <h2 className="text-sm font-semibold">Launch Configs ({assocSlots.length})</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
              {assocSlots.map((s) => (
                <button
                  key={s.slot_id}
                  type="button"
                  onClick={() => onInspectSlot(s.slot_id, "overview")}
                  className="ch-card ch-card-interactive rounded-xl p-3.5 text-left flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-semibold truncate">{s.display_name || s.slot_id}</div>
                    <div className="font-mono text-[var(--ch-muted)] mt-0.5">{s.slot_id}</div>
                  </div>
                  <ChevronRight className="w-4 h-4 text-[var(--ch-muted)] shrink-0" />
                </button>
              ))}
            </div>
          </section>
        )}
      </div>
    );
  }

  // ==================== LEVEL 1: CLEAN ENGINES HOME / OVERVIEW ====================
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Engines</h1>
        <p className="text-xs text-[var(--ch-muted)] mt-0.5">
          Router &amp; inference engines on this rig. Click any card to inspect doctor checks,
          updates, and associated models.
        </p>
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

      {/* Clean Grid of Engine Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {adapters.map((a) => {
          const lock = lockComponents[a.component];
          const staged = getStagedCandidate(a.component);
          const perf = computeEngineRelativePerf(a.component, matrixRows, families);
          const compatQuants = families.reduce(
            (acc, f) =>
              acc + f.variants.filter((v) => compatibleEnginesForFormat(v.format, updates?.adapters).includes(a.component)).length,
            0,
          );
          const cfgCount = slots.filter((s) => s.engine_component === a.component).length;

          return (
            <div
              key={a.component}
              role="button"
              tabIndex={0}
              onClick={() => onSelectEngine(a.component)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onSelectEngine(a.component);
                }
              }}
              className="ch-card ch-card-interactive rounded-xl p-4 cursor-pointer flex flex-col justify-between gap-3.5"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="space-y-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h3 className="font-semibold text-sm truncate">{a.component}</h3>
                    <span className="font-mono text-xs px-2 py-0.5 rounded ch-surface">
                      {lock?.active_version || (lock?.local_binary ? "local" : "available")}
                    </span>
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
                        Update: {staged}
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-[var(--ch-muted)]">
                    {a.matches_hardware ? "Matched to rig" : "Other GPU arch"} ·{" "}
                    {a.protocols.join(" / ")}
                  </div>
                </div>
                {a.github_url && (
                  <a
                    href={a.github_url}
                    target="_blank"
                    rel="noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1 text-xs text-[var(--ch-muted)] hover:text-[var(--ch-accent)] shrink-0"
                    title="Open GitHub repository"
                  >
                    GitHub <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>

              <div className="pt-2.5 border-t ch-divider flex items-center justify-between gap-3 text-xs tnum">
                <div className="min-w-0">
                  <div className="font-medium truncate">{perf.headline}</div>
                  <div className="text-[var(--ch-muted)] mt-0.5">
                    {compatQuants} quant{compatQuants === 1 ? "" : "s"} · {cfgCount} config
                    {cfgCount === 1 ? "" : "s"}
                  </div>
                </div>
                <ChevronRight className="w-4 h-4 text-[var(--ch-muted)] shrink-0" />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
