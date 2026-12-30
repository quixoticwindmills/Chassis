import { ChevronRight, ExternalLink, Eye, Plus, Trash2 } from "lucide-react";
import type {
  EngineSummary,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  RunConfig,
} from "../../types/chassis";
import { compatibleEnginesForFormat, fmtBytesGiB, hfFileUrl, hfRepoUrl } from "../../utils/format";

export interface FamilyDetailViewProps {
  family: ModelFamily;
  configs: RunConfig[];
  engines: EngineSummary[];
  bestPerfForArtifact: (art: ModelArtifact) => MatrixRow | null;
  onSelectFamily: (familyId: string | null) => void;
  onSelectVariant: (variantId: string | null) => void;
  onOpenBenchmarksForFamily: (familyName: string) => void;
  onAddQuant: (familyId: string) => void;
  onOpenCompanionModal: (family: ModelFamily, preselectVariant?: string) => void;
  onDetachCompanion: (familyId: string, assetId: string) => void;
  companionModal: React.ReactNode;
  addModal: React.ReactNode;
  downloadsTracker: React.ReactNode;
}

export function FamilyDetailView({
  family: activeFamily,
  configs,
  engines,
  bestPerfForArtifact,
  onSelectFamily,
  onSelectVariant,
  onOpenBenchmarksForFamily,
  onAddQuant,
  onOpenCompanionModal,
  onDetachCompanion,
  companionModal,
  addModal,
  downloadsTracker,
}: FamilyDetailViewProps) {
  const repoUrl = hfRepoUrl(activeFamily.hf_repo);

  return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-[var(--ch-muted)]">
              <button
                type="button"
                onClick={() => onSelectFamily(null)}
                className="underline hover:text-[var(--ch-fg)]"
              >
                Models
              </button>
              <ChevronRight className="w-3.5 h-3.5" />
              <span className="text-[var(--ch-fg)] font-medium">{activeFamily.name}</span>
            </div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-xl font-semibold tracking-tight">{activeFamily.name}</h1>
              {repoUrl && (
                <a
                  href={repoUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs ch-btn"
                >
                  Hugging Face
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            <p className="text-xs text-[var(--ch-muted)]">
              {activeFamily.origin || "Model Family"}
              {activeFamily.arch ? ` · arch: ${activeFamily.arch}` : ""}
              {activeFamily.params ? ` · ${activeFamily.params}` : ""}
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onOpenBenchmarksForFamily(activeFamily.name)}
              className="px-3 py-1.5 rounded-lg text-xs ch-btn"
            >
              View in Benchmarks
            </button>
            <button
              type="button"
              onClick={() => onAddQuant(activeFamily.family_id)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn-primary"
            >
              <Plus className="w-3.5 h-3.5" />
              Add Quant / File
            </button>
          </div>
        </div>

        {/* Clean Table of Quants / Versions */}
        <div className="ch-card rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr
                  className="border-b ch-divider text-[var(--ch-muted)]"
                  style={{ backgroundColor: "var(--ch-surface)" }}
                >
                  <th className="px-4 py-3 font-medium">Quant / Version</th>
                  <th className="px-3 py-3 font-medium">Format &amp; Size</th>
                  <th className="px-3 py-3 font-medium">Compatible Engine(s)</th>
                  <th className="px-3 py-3 font-medium text-right">Rig Performance</th>
                  <th className="px-3 py-3 font-medium text-right">Saved Configs</th>
                  <th className="px-4 py-3 font-medium text-right">Links</th>
                </tr>
              </thead>
              <tbody>
                {activeFamily.variants.map((v) => {
                  const compatibleEngines = compatibleEnginesForFormat(v.format, engines);
                  const best = bestPerfForArtifact(v);
                  const cfgCount = configs.filter((s) => s.artifact_id === v.artifact_id).length;
                  const fUrl = hfFileUrl(activeFamily.hf_repo, v.name);
                  return (
                    <tr
                      key={v.artifact_id}
                      onClick={() => onSelectVariant(v.artifact_id)}
                      className="matrix-row cursor-pointer"
                    >
                      <td className="px-4 py-3">
                        <div className="font-semibold text-sm">{v.quant || v.name}</div>
                        <div className="font-mono text-[11px] text-[var(--ch-muted)] truncate max-w-xs">
                          {v.name}
                        </div>
                      </td>
                      <td className="px-3 py-3 font-mono tnum">
                        <div>{v.format.toUpperCase()}</div>
                        <div className="text-[var(--ch-muted)]">{fmtBytesGiB(v.size_bytes)} GB</div>
                      </td>
                      <td className="px-3 py-3">
                        <div className="flex flex-wrap gap-1">
                          {compatibleEngines.slice(0, 3).map((e) => (
                            <span key={e} className="px-2 py-0.5 rounded font-mono ch-surface">
                              {e}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="px-3 py-3 text-right font-mono tnum">
                        {best ? (
                          <div>
                            <div className="font-semibold">
                              {Number(best.decode_tps).toFixed(1)} t/s
                            </div>
                            <div className="text-[var(--ch-muted)]">{String(best.engine ?? "")}</div>
                          </div>
                        ) : (
                          <span className="text-[var(--ch-muted)] font-sans">Not benchmarked</span>
                        )}
                      </td>
                      <td className="px-3 py-3 text-right font-mono tnum">
                        {cfgCount} config{cfgCount === 1 ? "" : "s"}
                      </td>
                      <td
                        className="px-4 py-3 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-2">
                          {fUrl && (
                            <a
                              href={fUrl}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 px-2 py-1 rounded ch-btn"
                              title="Open file on Hugging Face"
                            >
                              HF <ExternalLink className="w-3 h-3" />
                            </a>
                          )}
                          <button
                            type="button"
                            onClick={() => onSelectVariant(v.artifact_id)}
                            className="inline-flex items-center gap-0.5 text-[var(--ch-accent)] font-medium"
                          >
                            Details <ChevronRight className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Family-Level Vision / mmproj / Audio / Media & Companion Files */}
        <section className="ch-card rounded-xl p-4 space-y-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-sm flex items-center gap-1.5">
                <Eye className="w-4 h-4 text-[var(--ch-accent)]" />
                Vision / Media &amp; Companion Files
              </h2>
              <p className="text-[var(--ch-muted)] mt-0.5">
                Attach <code>mmproj</code>, vision, audio, media projectors, or speculative drafters
                once for this entire family (or scoped to a specific quant).
              </p>
            </div>
            <button
              type="button"
              onClick={() => onOpenCompanionModal(activeFamily)}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn"
            >
              <Plus className="w-3.5 h-3.5" />
              Attach mmproj / Media
            </button>
          </div>

          {(activeFamily.companions ?? []).length === 0 ? (
            <div className="ch-surface rounded-lg p-3.5 text-[var(--ch-muted)]">
              No mmproj, vision, audio, or drafter companion files attached to{" "}
              <strong>{activeFamily.name}</strong> yet.
            </div>
          ) : (
            <div className="space-y-2">
              {activeFamily.companions.map((c) => {
                const cFileUrl = hfFileUrl(c.hf_repo || activeFamily.hf_repo, c.name);
                return (
                  <div
                    key={c.asset_id}
                    className="p-3 rounded-lg ch-surface flex flex-wrap items-center justify-between gap-3"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="px-2 py-0.5 rounded-full font-medium ch-pill-ok uppercase text-[11px]">
                          {c.kind}
                        </span>
                        <span className="font-mono font-semibold truncate">{c.name}</span>
                        {c.size_bytes > 0 && (
                          <span className="font-mono text-[var(--ch-muted)] tnum">
                            {fmtBytesGiB(c.size_bytes)} GB
                          </span>
                        )}
                        <span className="text-[var(--ch-muted)]">
                          · {c.variant_ids.length ? `${c.variant_ids.length} quant(s)` : "All quants in family"}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-[var(--ch-muted)] truncate">
                        {c.path}
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {cFileUrl && (
                        <a
                          href={cFileUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 px-2 py-1 rounded ch-btn"
                        >
                          HF <ExternalLink className="w-3 h-3" />
                        </a>
                      )}
                      {!c.auto_discovered && (
                        <button
                          type="button"
                          onClick={() => onDetachCompanion(activeFamily.family_id, c.asset_id)}
                          className="p-1.5 rounded ch-btn-ghost text-[var(--ch-err)]"
                          title="Detach companion file"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {downloadsTracker}
        {companionModal}
        {addModal}
      </div>
  );
}
