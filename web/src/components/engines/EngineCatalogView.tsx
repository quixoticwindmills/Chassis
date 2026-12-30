import {
  AlertTriangle,
  ChevronRight,
  ExternalLink,
  GitFork,
  RefreshCw,
} from "lucide-react";
import type {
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
} from "../../utils/format";
import type { ReactNode } from "react";
import { tierBadgeClass } from "./helpers";

export interface EngineCatalogViewProps {
  engineList: EngineSummary[];
  families: ModelFamily[];
  configs: RunConfig[];
  matrixRows: MatrixRow[];
  lockComponents: UpdatesPayload["upstream_lock"]["components"];
  routerLock: UpdatesPayload["upstream_lock"]["components"][string] | undefined;
  routerMeta: {
    repo: string;
    github_url: string;
    releases_url: string;
  };
  reloading: boolean;
  onSelectEngine: (component: string | null) => void;
  onOpenForkModal: (engine: EngineSummary) => void;
  onReload: () => void;
  getStagedCandidate: (component: string) => StagedCandidate | null;
  forkModal: ReactNode;
}

export function EngineCatalogView({
  engineList,
  families,
  configs,
  matrixRows,
  lockComponents,
  routerLock,
  routerMeta,
  reloading,
  onSelectEngine,
  onOpenForkModal,
  onReload,
  getStagedCandidate,
  forkModal,
}: EngineCatalogViewProps) {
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
        onClick={onReload}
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
                          onOpenForkModal(eng);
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

    {forkModal}
  </div>
);
}
