import { ChevronRight, ExternalLink, Plus } from "lucide-react";
import type {
  ChatTemplateRecord,
  EngineSummary,
  LoraRecord,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RunConfig,
} from "../../types/chassis";
import { compatibleEnginesForFormat, fmtBytesGiB, fmtCtx, fmtGiB, hfFileUrl, hfRepoUrl } from "../../utils/format";
import { ConfigCard } from "../ConfigCard";

export interface VariantDetailViewProps {
  family: ModelFamily;
  variant: ModelArtifact;
  configs: RunConfig[];
  engines: EngineSummary[];
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  matrixRows: MatrixRow[];
  roles: RolesConfig | null;
  modelStates: Record<string, string | undefined>;
  onSelectFamily: (familyId: string | null) => void;
  onSelectVariant: (variantId: string | null) => void;
  onCreateConfigForVariant: (family: ModelFamily, variant: ModelArtifact) => Promise<void>;
  onInspectConfig: (configId: string) => void;
  onToggleStar: (config: RunConfig) => void;
  onRenameConfig?: (config: RunConfig, nextDisplayName: string | null) => Promise<void>;
  onDuplicateConfig: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onOpenCompanionModal: (family: ModelFamily, preselectVariant?: string) => void;
  companionModal: React.ReactNode;
  addModal: React.ReactNode;
}

export function VariantDetailView({
  family: activeFamily,
  variant: activeVariant,
  configs,
  engines,
  templates,
  loras,
  matrixRows,
  roles,
  modelStates,
  onSelectFamily,
  onSelectVariant,
  onCreateConfigForVariant,
  onInspectConfig,
  onToggleStar,
  onRenameConfig,
  onDuplicateConfig,
  onToggleLaunch,
  onOpenCompanionModal,
  companionModal,
  addModal,
}: VariantDetailViewProps) {
  const apiRoles = roles?.roles ?? [];
  const varConfigs = configs.filter((s) => s.artifact_id === activeVariant.artifact_id);
  const varBench = matrixRows.filter(
    (r) => r.artifact_sha256 === activeVariant.sha256 || r.model === activeVariant.name,
  );
  const compatLoras = loras.filter(
    (l) => !activeVariant.arch || !l.base_arch || l.base_arch.toLowerCase() === activeVariant.arch.toLowerCase(),
  );
  const repoUrl = hfRepoUrl(activeFamily.hf_repo);
  const fileUrl = hfFileUrl(activeFamily.hf_repo, activeVariant.name);
  const compatibleEngines = compatibleEnginesForFormat(activeVariant.format, engines);

  return (
      <div className="space-y-6">
        {/* Breadcrumb Header */}
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-[var(--ch-muted)] flex-wrap">
              <button
                type="button"
                onClick={() => {
                  onSelectVariant(null);
                  onSelectFamily(null);
                }}
                className="underline hover:text-[var(--ch-fg)]"
              >
                Models
              </button>
              <ChevronRight className="w-3.5 h-3.5" />
              <button
                type="button"
                onClick={() => onSelectVariant(null)}
                className="underline hover:text-[var(--ch-fg)]"
              >
                {activeFamily.name}
              </button>
              <ChevronRight className="w-3.5 h-3.5" />
              <span className="text-[var(--ch-fg)] font-medium">
                {activeVariant.quant || activeVariant.name}
              </span>
            </div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-xl font-semibold tracking-tight">
                {activeFamily.name} · {activeVariant.quant || activeVariant.format.toUpperCase()}
              </h1>
              {fileUrl && (
                <a
                  href={fileUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs ch-btn"
                >
                  Hugging Face File
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
              {!fileUrl && repoUrl && (
                <a
                  href={repoUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs ch-btn"
                >
                  Hugging Face Repo
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            <p className="text-xs font-mono text-[var(--ch-muted)]">{activeVariant.name}</p>
          </div>

          <button
            type="button"
            onClick={() => onCreateConfigForVariant(activeFamily, activeVariant)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium ch-btn-primary"
          >
            <Plus className="w-3.5 h-3.5" />
            Create Config
          </button>
        </div>

        {/* Variant Specs & Attached Add-ons */}
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-3.5 text-xs">
          <div className="ch-card rounded-xl p-4 space-y-2 min-w-0">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold">Artifact File</span>
              <span className="font-mono text-[var(--ch-muted)] whitespace-nowrap">
                {fmtBytesGiB(activeVariant.size_bytes)} GB
              </span>
            </div>
            <div className="font-mono break-all text-[var(--ch-muted)]">{activeVariant.path}</div>
            <div className="font-mono text-[var(--ch-muted)]">
              SHA-256:{" "}
              {activeVariant.sha256
                ? `${activeVariant.sha256.slice(0, 14)}…`
                : activeVariant.artifact_id.startsWith("sha256:")
                  ? `${activeVariant.artifact_id.slice(7, 21)}…`
                  : "unhashed"}
            </div>
            <div className="text-[var(--ch-muted)]">
              Format: <code>{activeVariant.format}</code>
              {activeVariant.quant_scheme ? ` · ${activeVariant.quant_scheme}` : ""}
              {activeVariant.quant_bits != null ? ` (${activeVariant.quant_bits}b)` : ""}
              {activeVariant.n_layer ? ` · ${activeVariant.n_layer} layers` : ""}
              {activeVariant.n_ctx_train ? ` · train ${fmtCtx(activeVariant.n_ctx_train)}` : ""}
            </div>
          </div>

          <div className="ch-card rounded-xl p-4 space-y-2">
            <div className="font-semibold">Compatible Engines &amp; Template</div>
            <div className="flex flex-wrap gap-1.5">
              {compatibleEngines.map((e) => (
                <span key={e} className="px-2 py-0.5 rounded font-mono ch-surface">
                  {e}
                </span>
              ))}
            </div>
            <div className="pt-1 text-[var(--ch-muted)]">
              Family Template:{" "}
              <span className="font-mono">
                {templates.find((t) => t.template_id === activeFamily.default_template_id)?.name ??
                  "Native / Embedded"}
              </span>
            </div>
          </div>

          <div className="ch-card rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold">LoRAs, Vision &amp; Media Files</span>
              <button
                type="button"
                onClick={() => onOpenCompanionModal(activeFamily, activeVariant.artifact_id)}
                className="underline"
                style={{ color: "var(--ch-accent)" }}
              >
                + Attach
              </button>
            </div>
            {(() => {
              const varCompanions = (activeFamily.companions ?? []).filter(
                (c) => c.variant_ids.length === 0 || c.variant_ids.includes(activeVariant.artifact_id),
              );
              const hasAny =
                compatLoras.length > 0 ||
                varCompanions.length > 0 ||
                Boolean(activeVariant.mmproj_path) ||
                Boolean(activeVariant.drafter_path);
              if (!hasAny) {
                return (
                  <div className="text-[var(--ch-muted)]">
                    No compatible LoRAs, mmproj/vision, audio, drafter, or abliteration files linked yet.
                  </div>
                );
              }
              return (
                <div className="space-y-1.5 font-mono">
                  {compatLoras.map((l) => (
                    <div key={l.lora_id} className="flex items-center justify-between gap-2">
                      <span className="truncate">{l.name}</span>
                      <span className="text-[var(--ch-muted)] shrink-0">
                        {l.rank ? `r=${l.rank}` : l.format}
                      </span>
                    </div>
                  ))}
                  {varCompanions.map((c) => (
                    <div key={c.asset_id} className="flex items-center justify-between gap-2">
                      <span className="truncate" title={c.path}>
                        {c.name}
                      </span>
                      <span className="px-1.5 rounded ch-surface font-sans shrink-0">{c.kind}</span>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>
        </div>

        {/* Saved Configs for this exact Variant */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Saved Configs ({varConfigs.length})</h2>
            <button
              type="button"
              onClick={() => onCreateConfigForVariant(activeFamily, activeVariant)}
              className="text-xs underline"
              style={{ color: "var(--ch-accent)" }}
            >
              + Create Config
            </button>
          </div>
          {varConfigs.length === 0 ? (
            <div className="ch-surface rounded-xl p-6 text-center text-xs text-[var(--ch-muted)]">
              No saved Configs for this quant yet.
            </div>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
              {varConfigs.map((config) => {
                const st = modelStates[config.config_id];
                const isLoaded = st === "ready" || st === "running";
                const isLoading = st === "starting" || st === "loading";
                const matchingBench = matrixRows.filter(
                  (r) =>
                    r.source !== "community" &&
                    r.engine === config.engine_component &&
                    (activeVariant.sha256 ? r.artifact_sha256 === activeVariant.sha256 : true),
                );
                const measuredDecodeTps = matchingBench.length
                  ? Math.max(...matchingBench.map((r) => Number(r.decode_tps ?? 0)))
                  : null;
                return (
                  <ConfigCard
                    key={config.config_id}
                    config={config}
                    pinnedRoles={apiRoles.filter((r) => r.config_id === config.config_id)}
                    allRoles={apiRoles}
                    artifact={activeVariant}
                    family={activeFamily}
                    isLoaded={isLoaded}
                    isLoading={isLoading}
                    measuredDecodeTps={measuredDecodeTps}
                    onInspect={onInspectConfig}
                    onToggleStar={onToggleStar}
                    onRename={onRenameConfig}
                    onDuplicate={onDuplicateConfig}
                    onToggleLaunch={onToggleLaunch}
                  />
                );
              })}
            </div>
          )}
        </section>

        {/* Variant-Scoped Benchmarks */}
        {varBench.length > 0 && (
          <section className="space-y-2.5">
            <h2 className="text-sm font-semibold">Benchmarks for This Quant ({varBench.length})</h2>
            <div className="ch-card rounded-xl overflow-hidden">
              <table className="w-full text-left border-collapse text-xs tnum">
                <thead>
                  <tr
                    className="border-b ch-divider text-[var(--ch-muted)]"
                    style={{ backgroundColor: "var(--ch-surface)" }}
                  >
                    <th className="px-4 py-2.5">Engine</th>
                    <th className="px-3 py-2.5">GPU &amp; Ctx</th>
                    <th className="px-3 py-2.5 text-right">Decode</th>
                    <th className="px-3 py-2.5 text-right">Prefill</th>
                    <th className="px-4 py-2.5 text-right">Peak VRAM</th>
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {varBench.map((b, i) => (
                    <tr key={i} className="matrix-row">
                      <td className="px-4 py-2.5 font-sans font-medium">{String(b.engine ?? "—")}</td>
                      <td className="px-3 py-2.5 font-sans text-[var(--ch-muted)]">
                        {String(b.gpu ?? "—")} · {fmtCtx(Number(b.n_ctx ?? 0))}
                      </td>
                      <td className="px-3 py-2.5 text-right font-semibold">
                        {b.decode_tps ? `${Number(b.decode_tps).toFixed(1)} tok/s` : "—"}
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        {b.prefill_tps ? `${Math.round(Number(b.prefill_tps))} tok/s` : "—"}
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        {b.peak_vram_mib ? `${fmtGiB(Number(b.peak_vram_mib))} GB` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
        {companionModal}
        {addModal}
      </div>
  );
}
