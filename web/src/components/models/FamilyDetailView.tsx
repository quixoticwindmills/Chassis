import { useState, type ReactNode } from "react";
import { ChevronRight, ExternalLink, Layers, Plus, Trash2 } from "lucide-react";
import type {
  ChatTemplateRecord,
  CompanionKind,
  EngineSummary,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RunConfig,
} from "../../types/chassis";
import {
  compatibleEnginesForFormat,
  findRoleByTag,
  fmtBytesGiB,
  hfFileUrl,
  hfRepoUrl,
  resolveRoleColor,
} from "../../utils/format";

export interface FamilyDetailViewProps {
  family: ModelFamily;
  configs: RunConfig[];
  engines: EngineSummary[];
  templates: ChatTemplateRecord[];
  bestPerfForArtifact: (art: ModelArtifact) => MatrixRow | null;
  onSelectFamily: (familyId: string | null) => void;
  onSelectVariant: (variantId: string | null) => void;
  onOpenBenchmarksForFamily: (familyId: string) => void;
  onAddQuant: (familyId: string) => void;
  onOpenCompanionModal: (family: ModelFamily, preselectVariant?: string, preselectKind?: CompanionKind) => void;
  onDetachCompanion: (familyId: string, assetId: string) => void;
  onDeleteTemplate: (templateId: string) => void;
  onImportTemplate: (body: {
    template_id?: string;
    family_id?: string | null;
    jinja_source?: string;
    local_path?: string;
    hf_repo?: string;
    filename?: string;
    strict?: boolean;
  }) => Promise<void>;
  companionModal: React.ReactNode;
  addModal: React.ReactNode;
  downloadsTracker: React.ReactNode;
  roles?: RolesConfig | null;
  onUpdateFamilyTags?: (familyId: string, tags: string[]) => void;
}

export function FamilyDetailView({
  family: activeFamily,
  configs,
  engines,
  templates,
  bestPerfForArtifact,
  onSelectFamily,
  onSelectVariant,
  onOpenBenchmarksForFamily,
  onAddQuant,
  onOpenCompanionModal,
  onDetachCompanion,
  onDeleteTemplate,
  onImportTemplate,
  companionModal,
  addModal,
  downloadsTracker,
  roles,
  onUpdateFamilyTags,
}: FamilyDetailViewProps) {
  const [familyTagInput, setFamilyTagInput] = useState("");
  const [tagToRemove, setTagToRemove] = useState<string | null>(null);

  const familyArtifactIds = new Set(activeFamily.variants.map((v) => v.artifact_id));
  const currentTags = activeFamily.default_tags ?? [];
  const apiRoles = roles?.roles ?? [];
  const isTagPresent = (tag: string) =>
    currentTags.some((existing) => existing.toLowerCase() === tag.trim().toLowerCase());
  const addFamilyTag = (raw: string) => {
    const tag = raw.trim();
    setFamilyTagInput("");
    if (!tag || !onUpdateFamilyTags || isTagPresent(tag)) return;
    onUpdateFamilyTags(activeFamily.family_id, [...currentTags, tag]);
  };
  const roleQuickAddTags = apiRoles
    .map((role) => role.id)
    .filter((id) => !isTagPresent(id));
  const existingCustomTags = Array.from(
    new Set(
      configs
        .filter((c) => familyArtifactIds.has(c.artifact_id))
        .flatMap((c) => c.tags ?? [])
        .map((t) => t.trim())
        .filter(Boolean),
    ),
  ).filter((tag) => !isTagPresent(tag) && !apiRoles.some((r) => r.id.toLowerCase() === tag.toLowerCase()));
  const affectedConfigsForRemoval = tagToRemove
    ? configs.filter(
        (c) =>
          familyArtifactIds.has(c.artifact_id) &&
          (c.tags ?? []).some((t) => t.toLowerCase() === tagToRemove.toLowerCase()),
      )
    : [];
  const nextTagsAfterRemoval = tagToRemove
    ? currentTags.filter((t) => t !== tagToRemove)
    : currentTags;
  const repoUrl = hfRepoUrl(activeFamily.hf_repo);

  const [templateFormOpen, setTemplateFormOpen] = useState(false);
  const [templateSource, setTemplateSource] = useState<"local" | "hf" | "inline">("local");
  const [templateId, setTemplateId] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [hfRepo, setHfRepo] = useState("");
  const [hfFilename, setHfFilename] = useState("chat_template.jinja");
  const [jinjaSource, setJinjaSource] = useState("");
  const [importingTemplate, setImportingTemplate] = useState(false);

  const companions = activeFamily.companions ?? [];
  const mediaCompanions = companions.filter((c) =>
    ["mmproj", "vision", "audio", "media"].includes(c.kind),
  );
  const drafterCompanions = companions.filter((c) => c.kind === "drafter");
  const abliterationCompanions = companions.filter((c) => c.kind === "abliteration");

  const usedTemplateIds = new Set(
    configs
      .filter((c) => familyArtifactIds.has(c.artifact_id))
      .map((c) => c.runtime.chat_template_id)
      .filter((id): id is string => Boolean(id)),
  );
  const familyTemplates = (templates ?? []).filter(
    (t) =>
      t.family_id === activeFamily.family_id ||
      (!t.family_id &&
        (t.template_id === activeFamily.default_template_id || usedTemplateIds.has(t.template_id))),
  );

  const renderCompanionRows = (items: typeof companions) => (
    <div className="space-y-2">
      {items.map((c) => {
        const cFileUrl = hfFileUrl(c.hf_repo || activeFamily.hf_repo, c.name);
        return (
          <div
            key={c.asset_id}
            className="p-3 rounded-lg ch-surface flex flex-wrap items-center justify-between gap-3"
          >
            <div className="min-w-0 space-y-0.5">
              <div className="flex items-center gap-2 flex-wrap">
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
              <div className="font-mono text-[11px] text-[var(--ch-muted)] truncate">{c.path}</div>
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
  );

  const renderSubsection = ({
    title,
    count,
    actionLabel,
    onAction,
    emptyMessage,
    children,
  }: {
    title: string;
    count: number;
    actionLabel: string;
    onAction: () => void;
    emptyMessage: string;
    children: ReactNode;
  }) => (
    <div className="pt-4 border-t ch-divider space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h3 className="font-semibold text-xs text-[var(--ch-fg)]">{title}</h3>
          <span className="px-1.5 py-0.5 rounded font-mono text-[10px] ch-surface text-[var(--ch-muted)] tnum">
            {count}
          </span>
        </div>
        <button
          type="button"
          onClick={onAction}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ch-btn shrink-0"
        >
          <Plus className="w-3 h-3" />
          {actionLabel}
        </button>
      </div>
      {count === 0 ? (
        <div className="ch-surface rounded-lg px-3 py-2.5 text-[var(--ch-muted)]">
          {emptyMessage}
        </div>
      ) : (
        children
      )}
    </div>
  );

  const handleTemplateSubmit = async () => {
    const body: Parameters<typeof onImportTemplate>[0] = {
      family_id: activeFamily.family_id,
      template_id: templateId.trim() || undefined,
      strict: true,
    };
    if (templateSource === "local") {
      if (!localPath.trim()) return;
      body.local_path = localPath.trim();
    } else if (templateSource === "hf") {
      if (!hfRepo.trim()) return;
      body.hf_repo = hfRepo.trim();
      if (hfFilename.trim()) body.filename = hfFilename.trim();
    } else {
      if (!jinjaSource.trim() || !templateId.trim()) return;
      body.jinja_source = jinjaSource;
    }
    setImportingTemplate(true);
    try {
      await onImportTemplate(body);
      setTemplateFormOpen(false);
      setTemplateId("");
      setLocalPath("");
      setHfRepo("");
      setHfFilename("chat_template.jinja");
      setJinjaSource("");
    } finally {
      setImportingTemplate(false);
    }
  };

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
              onClick={() => onOpenBenchmarksForFamily(activeFamily.family_id)}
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

        <div className="ch-card rounded-xl p-4 space-y-2.5 text-xs">
          <div>
            <h2 className="font-semibold text-sm">Family Tags</h2>
            <p className="text-[var(--ch-muted)] mt-0.5">
              Automatically applied to new configs and synced to existing configs in this family.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5 items-center">
            {currentTags.map((tag) => {
              const role = findRoleByTag(apiRoles, tag);
              const color = role ? resolveRoleColor(role.color) : null;
              return (
                <span
                  key={tag}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border"
                  style={
                    color
                      ? {
                          borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                          backgroundColor: `color-mix(in srgb, ${color} 8%, transparent)`,
                          color,
                        }
                      : { borderColor: "var(--ch-border)", color: "var(--ch-muted)" }
                  }
                >
                  {tag}
                  <button
                    type="button"
                    aria-label={`Remove tag ${tag}`}
                    onClick={() => setTagToRemove(tag)}
                  >
                    ×
                  </button>
                </span>
              );
            })}
            <input
              type="text"
              value={familyTagInput}
              placeholder="Add tag"
              onChange={(event) => {
                const value = event.target.value;
                if (value.endsWith(",")) addFamilyTag(value.replace(/,+$/, ""));
                else setFamilyTagInput(value);
              }}
              onBlur={() => {
                if (familyTagInput.trim()) addFamilyTag(familyTagInput);
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === ",") {
                  event.preventDefault();
                  addFamilyTag(familyTagInput);
                }
              }}
              className="px-2 py-1 rounded-lg ch-btn min-w-32"
            />
          </div>
          {(roleQuickAddTags.length > 0 || existingCustomTags.length > 0) && (
            <div className="flex flex-wrap gap-1">
              {[...roleQuickAddTags, ...existingCustomTags].map((tag) => (
                <button
                  key={tag}
                  type="button"
                  onClick={() => addFamilyTag(tag)}
                  className="px-2 py-0.5 rounded-md text-xs font-mono border ch-btn-ghost"
                  style={{ borderColor: "var(--ch-border)" }}
                >
                  + {tag}
                </button>
              ))}
            </div>
          )}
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

        {/* Family-Level Companion Files */}
        <section className="ch-card rounded-xl p-4 space-y-4 text-xs">
          <div>
            <h2 className="font-semibold text-sm flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-[var(--ch-accent)]" />
              Companion Files
            </h2>
            <p className="text-[var(--ch-muted)] mt-0.5">
              Manage media projectors, speculative drafters, abliteration files, and chat templates
              for this model family.
            </p>
          </div>

          {renderSubsection({
            title: "Image / Media",
            count: mediaCompanions.length,
            actionLabel: "Add",
            onAction: () => onOpenCompanionModal(activeFamily, undefined, "mmproj"),
            emptyMessage: `No image or media companion files (mmproj, vision, audio) attached to ${activeFamily.name}.`,
            children: renderCompanionRows(mediaCompanions),
          })}

          {renderSubsection({
            title: "Drafters",
            count: drafterCompanions.length,
            actionLabel: "Add",
            onAction: () => onOpenCompanionModal(activeFamily, undefined, "drafter"),
            emptyMessage: `No speculative drafter files attached to ${activeFamily.name}.`,
            children: renderCompanionRows(drafterCompanions),
          })}

          {renderSubsection({
            title: "Abliteration",
            count: abliterationCompanions.length,
            actionLabel: "Add",
            onAction: () => onOpenCompanionModal(activeFamily, undefined, "abliteration"),
            emptyMessage: `No abliteration or decensor files attached to ${activeFamily.name}.`,
            children: renderCompanionRows(abliterationCompanions),
          })}

          {renderSubsection({
            title: "Chat Templates",
            count: familyTemplates.length,
            actionLabel: "Add",
            onAction: () => setTemplateFormOpen((open) => !open),
            emptyMessage: `No chat templates assigned to ${activeFamily.name}.`,
            children: (
              <div className="space-y-2">
                {familyTemplates.map((t) => {
                  const minjaOk = t.dialect?.minja_ok ?? t.minja_ok;
                  const jinja2Ok = t.dialect?.jinja2_ok ?? t.jinja2_ok;
                  return (
                    <div
                      key={t.template_id}
                      className="p-3 rounded-lg ch-surface flex flex-wrap items-center justify-between gap-3"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono font-semibold truncate">
                            {t.name || t.template_id}
                          </span>
                          {(minjaOk !== undefined || jinja2Ok !== undefined) && (
                            <span
                              className={`text-[11px] ${
                                minjaOk ? "text-[var(--ch-muted)]" : "text-[var(--ch-warn)]"
                              }`}
                            >
                              · minja {minjaOk ? "OK" : "no"} · jinja2 {jinja2Ok ? "OK" : "no"}
                            </span>
                          )}
                        </div>
                        <div className="font-mono text-[11px] text-[var(--ch-muted)] truncate">
                          {t.path}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onDeleteTemplate(t.template_id)}
                        className="p-1.5 rounded ch-btn-ghost text-[var(--ch-err)] shrink-0"
                        title="Delete chat template"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            ),
          })}

          {templateFormOpen && (
              <div className="rounded-lg border ch-divider p-3 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">Import chat template for {activeFamily.name}</span>
                  <button
                    type="button"
                    onClick={() => setTemplateFormOpen(false)}
                    className="px-2 py-0.5 rounded ch-btn"
                  >
                    Close
                  </button>
                </div>
                <label className="space-y-1 block">
                  <span className="text-[var(--ch-muted)]">Source</span>
                  <select
                    value={templateSource}
                    onChange={(e) => setTemplateSource(e.target.value as typeof templateSource)}
                    className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                  >
                    <option value="local">Local File Path</option>
                    <option value="hf">Hugging Face Repo</option>
                    <option value="inline">Inline Jinja</option>
                  </select>
                </label>
                <label className="space-y-1 block">
                  <span className="text-[var(--ch-muted)]">
                    Template ID {templateSource === "inline" ? "(required)" : "(optional)"}
                  </span>
                  <input
                    type="text"
                    value={templateId}
                    onChange={(e) => setTemplateId(e.target.value)}
                    placeholder="e.g. qwen3-chat"
                    className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                  />
                </label>
                {templateSource === "local" && (
                  <label className="space-y-1 block">
                    <span className="text-[var(--ch-muted)]">Local File Path</span>
                    <input
                      type="text"
                      value={localPath}
                      onChange={(e) => setLocalPath(e.target.value)}
                      placeholder="/mnt/models/chat_template.jinja"
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                  </label>
                )}
                {templateSource === "hf" && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="space-y-1 block">
                      <span className="text-[var(--ch-muted)]">Hugging Face Repo</span>
                      <input
                        type="text"
                        value={hfRepo}
                        onChange={(e) => setHfRepo(e.target.value)}
                        placeholder="owner/repo"
                        className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                      />
                    </label>
                    <label className="space-y-1 block">
                      <span className="text-[var(--ch-muted)]">Filename</span>
                      <input
                        type="text"
                        value={hfFilename}
                        onChange={(e) => setHfFilename(e.target.value)}
                        placeholder="chat_template.jinja"
                        className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                      />
                    </label>
                  </div>
                )}
                {templateSource === "inline" && (
                  <label className="space-y-1 block">
                    <span className="text-[var(--ch-muted)]">Inline Jinja</span>
                    <textarea
                      value={jinjaSource}
                      onChange={(e) => setJinjaSource(e.target.value)}
                      placeholder="{% for message in messages %}{{ message.content }}{% endfor %}"
                      rows={8}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                  </label>
                )}
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setTemplateFormOpen(false)}
                    className="px-3 py-1.5 rounded-lg ch-btn"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={
                      importingTemplate ||
                      (templateSource === "local" && !localPath.trim()) ||
                      (templateSource === "hf" && !hfRepo.trim()) ||
                      (templateSource === "inline" && (!jinjaSource.trim() || !templateId.trim()))
                    }
                    onClick={() => void handleTemplateSubmit()}
                    className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {importingTemplate ? "Importing..." : "Import Template"}
                  </button>
                </div>
              </div>
            )}
        </section>

        {downloadsTracker}
        {companionModal}
        {addModal}
        {tagToRemove && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
            role="dialog"
            aria-modal="true"
            onClick={(e) => {
              if (e.target === e.currentTarget) setTagToRemove(null);
            }}
          >
            <div className="ch-card rounded-xl p-5 w-full max-w-md space-y-3 text-xs shadow-2xl border ch-divider">
              <h2 className="font-semibold text-sm">
                Remove tag &quot;{tagToRemove}&quot; from {activeFamily.name}?
              </h2>
              <p className="text-[var(--ch-muted)]">
                Removing this family tag will also remove &quot;{tagToRemove}&quot; from all existing
                configs in this family that currently have it, and stop auto-applying it to new
                configs.
              </p>
              {affectedConfigsForRemoval.length > 0 ? (
                <div className="space-y-1.5">
                  <div className="font-medium">
                    Affected configs ({affectedConfigsForRemoval.length}):
                  </div>
                  <ul className="max-h-32 overflow-y-auto space-y-1">
                    {affectedConfigsForRemoval.map((c) => (
                      <li key={c.config_id} className="font-mono text-[var(--ch-muted)]">
                        {c.config_id}
                        {c.display_name ? ` · ${c.display_name}` : ""}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="text-[var(--ch-muted)]">
                  No existing configs in this family currently have this tag.
                </p>
              )}
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setTagToRemove(null)}
                  className="px-3 py-1.5 rounded-lg ch-btn"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (onUpdateFamilyTags) onUpdateFamilyTags(activeFamily.family_id, nextTagsAfterRemoval);
                    setTagToRemove(null);
                  }}
                  className="px-3 py-1.5 rounded-lg font-medium ch-btn-primary"
                >
                  Remove Tag
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
  );
}
