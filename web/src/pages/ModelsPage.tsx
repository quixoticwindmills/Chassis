import { useEffect, useRef, useState } from "react";
import { ChevronRight, Eye, ExternalLink, Plus, RefreshCw, X } from "lucide-react";
import { api } from "../api/client";
import { useDownloadStream } from "../api/useTelemetryStream";
import type {
  ChatTemplateRecord,
  CompanionKind,
  DiscoveredMediaFile,
  DownloadJob,
  EngineSummary,
  HardwareProfile,
  LoraRecord,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  RunConfig,
} from "../types/chassis";
import { artifactMatchesMatrixRow, compatibleEnginesForFormat, fmtBytesGiB, hfRepoUrl } from "../utils/format";
import { FamilyDetailView } from "../components/models/FamilyDetailView";
import { HfDownloaderPanel } from "../components/models/HfDownloaderPanel";
import { VariantDetailView } from "../components/models/VariantDetailView";
interface ModelsPageProps {
  families: ModelFamily[];
  configs: RunConfig[];
  engines: EngineSummary[];
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  matrixRows: MatrixRow[];
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  routerStatus: RouterStatus | null;
  selectedFamilyId: string | null;
  selectedVariantId: string | null;
  engineFilter: string;
  onSelectFamily: (familyId: string | null) => void;
  onSelectVariant: (variantId: string | null) => void;
  onClearEngineFilter: () => void;
  onRefreshAll: () => Promise<void>;
  onCreateConfigForVariant: (family: ModelFamily, variant: ModelArtifact) => Promise<void>;
  onInspectConfig: (configId: string) => void;
  onToggleStar: (config: RunConfig) => void;
  onRenameConfig?: (config: RunConfig, nextDisplayName: string | null) => Promise<void>;
  onDuplicateConfig: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onOpenBenchmarksForFamily: (familyId: string) => void;
  onToast: (msg: string) => void;
}

export function ModelsPage({
  families,
  configs,
  engines,
  templates,
  loras,
  matrixRows,
  hardware: _hardware,
  roles,
  routerStatus,
  selectedFamilyId,
  selectedVariantId,
  engineFilter,
  onSelectFamily,
  onSelectVariant,
  onClearEngineFilter,
  onRefreshAll,
  onCreateConfigForVariant,
  onInspectConfig,
  onToggleStar,
  onRenameConfig,
  onDuplicateConfig,
  onToggleLaunch,
  onOpenBenchmarksForFamily,
  onToast,
}: ModelsPageProps) {
  const [addModalOpen, setAddModalOpen] = useState(false);
  const [hfQuery, setHfQuery] = useState("");
  const [hfResults, setHfResults] = useState<
    { repo_id: string; downloads?: number; likes?: number }[]
  >([]);
  const [hfSelectedRepo, setHfSelectedRepo] = useState<string>("");
  const [hfFiles, setHfFiles] = useState<
    { path: string; size?: number; size_bytes?: number }[]
  >([]);
  const [localRootInput, setLocalRootInput] = useState("");
  const [targetFamilyChoice, setTargetFamilyChoice] = useState<string>("auto");
  const [newFamilyName, setNewFamilyName] = useState("");
  const [scanning, setScanning] = useState(false);
  const [busyHf, setBusyHf] = useState(false);
  const { downloads: wsDownloads, dismissDownload } = useDownloadStream();
  const [downloadJobs, setDownloadJobs] = useState<Record<string, DownloadJob>>({});
  const completedJobIdsRef = useRef<Set<string>>(new Set());
  const [companionModalFamily, setCompanionModalFamily] = useState<ModelFamily | null>(null);
  const [discoveredMedia, setDiscoveredMedia] = useState<DiscoveredMediaFile[]>([]);
  const [companionKind, setCompanionKind] = useState<CompanionKind>("mmproj");
  const [companionPath, setCompanionPath] = useState("");
  const [companionVariantId, setCompanionVariantId] = useState<string>("all");

  // Hydrate initial download jobs from daemon
  useEffect(() => {
    api
      .listDownloads()
      .then((res) => {
        const next: Record<string, DownloadJob> = {};
        for (const j of res.downloads ?? []) {
          next[j.job_id] = j;
          if (j.status === "completed") {
            completedJobIdsRef.current.add(j.job_id);
          }
        }
        setDownloadJobs(next);
      })
      .catch(() => {});
  }, []);

  // Merge WS download_progress updates and refresh library on completion
  useEffect(() => {
    if (!wsDownloads || Object.keys(wsDownloads).length === 0) return;
    let newlyCompleted = false;
    for (const [id, incoming] of Object.entries(wsDownloads)) {
      if (incoming.status === "completed" && !completedJobIdsRef.current.has(id)) {
        completedJobIdsRef.current.add(id);
        newlyCompleted = true;
      }
    }
    setDownloadJobs((prev) => {
      const next = { ...prev };
      for (const [id, incoming] of Object.entries(wsDownloads)) {
        next[id] = { ...prev[id], ...incoming };
      }
      return next;
    });
    if (newlyCompleted) {
      void api.scanArtifacts().then(() => onRefreshAll()).catch(() => {});
    }
  }, [wsDownloads, onRefreshAll]);

  const openCompanionModal = (
    fam: ModelFamily,
    preselectVariant?: string,
    preselectKind?: CompanionKind,
  ) => {
    setCompanionModalFamily(fam);
    setCompanionKind(preselectKind ?? "mmproj");
    setCompanionPath("");
    setCompanionVariantId(preselectVariant ?? "all");
    api
      .getDiscoveredMedia()
      .then((res) => setDiscoveredMedia(res.media))
      .catch(() => setDiscoveredMedia([]));
  };

  const handleAttachCompanion = async () => {
    if (!companionModalFamily || !companionPath.trim()) return;
    try {
      await api.attachFamilyCompanion(companionModalFamily.family_id, {
        kind: companionKind,
        path: companionPath.trim(),
        variant_ids: companionVariantId === "all" ? [] : [companionVariantId],
        set_as_default_mmproj: companionKind === "mmproj" || companionKind === "vision",
      });
      await onRefreshAll();
      setCompanionModalFamily(null);
      onToast(`Attached ${companionKind} file to ${companionModalFamily.name}`);
    } catch (err) {
      onToast(`Attach failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDetachCompanion = async (familyId: string, assetId: string) => {
    try {
      await api.detachFamilyCompanion(familyId, assetId);
      await onRefreshAll();
      onToast("Detached companion file");
    } catch (err) {
      onToast(`Detach failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDeleteTemplate = async (templateId: string) => {
    try {
      await api.deleteTemplate(templateId);
      await onRefreshAll();
      onToast(`Deleted chat template ${templateId}`);
    } catch (err) {
      onToast(`Delete template failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleUpdateFamilyTags = async (familyId: string, tags: string[]) => {
    try {
      const res = await api.updateFamilyTags(familyId, tags, true);
      await onRefreshAll();
      const updatedCount = res.updated_config_ids?.length ?? 0;
      onToast(
        updatedCount > 0
          ? `Family tags updated — synced to ${updatedCount} config${updatedCount === 1 ? "" : "s"}`
          : "Family tags updated",
      );
    } catch (err) {
      onToast(`Family tags update failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleImportTemplate = async (body: {
    template_id?: string;
    family_id?: string | null;
    jinja_source?: string;
    local_path?: string;
    hf_repo?: string;
    filename?: string;
    strict?: boolean;
  }) => {
    try {
      const rec = await api.importTemplate(body);
      await onRefreshAll();
      onToast(`Imported chat template ${rec.template_id}`);
    } catch (err) {
      onToast(`Template import failed: ${err instanceof Error ? err.message : String(err)}`);
      throw err;
    }
  };

  const renderCompanionModal = () =>
    companionModalFamily ? (
      <div
        className="fixed inset-0 z-50 flex items-center justify-center p-4"
        style={{ backgroundColor: "rgba(0,0,0,0.52)" }}
        onClick={(e) => {
          if (e.target === e.currentTarget) setCompanionModalFamily(null);
        }}
      >
        <div
          className="w-full max-w-lg rounded-xl border ch-divider p-5 space-y-4 text-xs"
          style={{ backgroundColor: "var(--ch-bg)" }}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold">
              Add Companion File — {companionModalFamily.name}
            </h2>
            <button
              type="button"
              onClick={() => setCompanionModalFamily(null)}
              className="p-1.5 rounded-lg ch-btn"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {discoveredMedia.length > 0 && (
            <div className="space-y-1.5">
              <div className="font-medium text-[var(--ch-muted)]">
                Discovered Companion Files in Model Roots (1-click select)
              </div>
              <div className="max-h-36 overflow-y-auto space-y-1">
                {discoveredMedia.map((m) => (
                  <button
                    key={m.path}
                    type="button"
                    onClick={() => {
                      setCompanionPath(m.path);
                      setCompanionKind(m.kind);
                    }}
                    className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg ch-surface hover:border-[var(--ch-accent)] text-left"
                  >
                    <span className="font-mono truncate">{m.name}</span>
                    <span className="text-[var(--ch-muted)] shrink-0">
                      {m.kind} · {fmtBytesGiB(m.size_bytes)} GB
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Type</span>
              <select
                value={companionKind}
                onChange={(e) => setCompanionKind(e.target.value as CompanionKind)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="mmproj">mmproj (Multimodal Projector)</option>
                <option value="vision">Vision Encoder</option>
                <option value="audio">Audio Encoder</option>
                <option value="media">Other Media File</option>
                <option value="drafter">Speculative Drafter</option>
                <option value="abliteration">Abliteration / Decensor</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Scope</span>
              <select
                value={companionVariantId}
                onChange={(e) => setCompanionVariantId(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="all">Whole Model Family</option>
                {companionModalFamily.variants.map((v) => (
                  <option key={v.artifact_id} value={v.artifact_id}>
                    Only {v.quant || v.name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[var(--ch-muted)]">Local File Path</span>
            <input
              type="text"
              value={companionPath}
              onChange={(e) => setCompanionPath(e.target.value)}
              placeholder="/mnt/models/mmproj-Qwen3-VL-BF16.gguf"
              className="w-full px-3 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>

          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setCompanionModalFamily(null)}
              className="px-3 py-1.5 rounded-lg ch-btn"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={handleAttachCompanion}
              className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
            >
              Attach File
            </button>
          </div>
        </div>
      </div>
    ) : null;

  const modelStates = routerStatus?.live.model_states ?? {};

  const handleScan = async () => {
    setScanning(true);
    try {
      const res = await api.scanArtifacts();
      await onRefreshAll();
      onToast(`Scanned ${res.count} local & zero-copy artifacts`);
    } catch (err) {
      onToast(`Scan failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setScanning(false);
    }
  };

  const handleAddExternalRoot = async () => {
    if (!localRootInput.trim()) return;
    try {
      await api.addExternalRoot(localRootInput.trim());
      await api.scanArtifacts();
      await onRefreshAll();
      setLocalRootInput("");
      onToast("Registered zero-copy external model root");
    } catch (err) {
      onToast(`Failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleHfSearch = async () => {
    if (!hfQuery.trim()) return;
    setBusyHf(true);
    try {
      const res = await api.searchHf(hfQuery.trim());
      setHfResults(res.results);
      if (hfQuery.includes("/")) {
        const [owner, repo] = hfQuery.trim().split("/", 2);
        setHfSelectedRepo(hfQuery.trim());
        const filesRes = await api.getHfFiles(owner, repo);
        setHfFiles(filesRes.files);
      }
    } catch (err) {
      onToast(`HF search failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyHf(false);
    }
  };

  const handleInspectHfRepo = async (repoId: string) => {
    setHfSelectedRepo(repoId);
    const [owner, repo] = repoId.split("/", 2);
    if (!owner || !repo) return;
    setBusyHf(true);
    try {
      const res = await api.getHfFiles(owner, repo);
      setHfFiles(res.files);
    } catch (err) {
      onToast(`Could not list repo files: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyHf(false);
    }
  };

  const handleDownloadHfFile = async (filename: string) => {
    if (!hfSelectedRepo) return;
    try {
      const rawNew = newFamilyName.trim();
      const familySlug = rawNew
        ? rawNew
            .toLowerCase()
            .replace(/[^a-z0-9._-]+/g, "-")
            .replace(/^-+|-+$/g, "")
        : targetFamilyChoice !== "auto"
          ? targetFamilyChoice
          : undefined;
      const job = await api.downloadHf(hfSelectedRepo, filename, {
        family_slug: familySlug,
      });
      setDownloadJobs((prev) => ({ ...prev, [job.job_id]: job }));
      setAddModalOpen(false);
      setNewFamilyName("");
      onToast(`Queued download ${filename} (${job.job_id})`);
    } catch (err) {
      onToast(`Download error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCancelOrRemoveDownload = async (jobId: string) => {
    try {
      const res = await api.deleteDownload(jobId);
      setDownloadJobs((prev) => {
        const next = { ...prev };
        if (res.cancelled) {
          next[jobId] = { ...prev[jobId], status: "cancelled" };
        } else {
          delete next[jobId];
        }
        return next;
      });
      if (!res.cancelled) dismissDownload(jobId);
      onToast(res.cancelled ? `Cancelled download ${jobId}` : `Removed download ${jobId}`);
    } catch (err) {
      onToast(`Download action failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const activeJobsList = Object.values(downloadJobs);
  const renderDownloadsTracker = () =>
    activeJobsList.length > 0 ? (
      <div className="ch-card rounded-xl p-3.5 space-y-2 text-xs">
        <div className="font-semibold flex items-center justify-between">
          <span>Download Jobs ({activeJobsList.length})</span>
          <span className="text-[var(--ch-muted)] font-normal">Live progress via WebSocket</span>
        </div>
        <div className="space-y-1.5">
          {activeJobsList.map((job) => {
            const pct =
              job.total_bytes > 0
                ? Math.min(100, Math.round((job.bytes_downloaded / job.total_bytes) * 100))
                : job.status === "completed"
                  ? 100
                  : 0;
            const isActive = job.status === "queued" || job.status === "downloading";
            return (
              <div key={job.job_id} className="p-2.5 rounded-lg ch-surface space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        job.status === "completed"
                          ? "ch-pill-ok"
                          : job.status === "failed"
                            ? "ch-pill-err"
                            : "ch-pill-warn"
                      }`}
                    >
                      {job.status}
                    </span>
                    <span className="font-mono truncate">{job.repo_id}</span>
                    {job.filename && (
                      <span className="font-mono text-[var(--ch-muted)] truncate">
                        {job.filename}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[var(--ch-muted)] tnum">
                      {fmtBytesGiB(job.bytes_downloaded)}
                      {job.total_bytes > 0 ? ` / ${fmtBytesGiB(job.total_bytes)}` : ""} GB ({pct}%)
                    </span>
                    <button
                      type="button"
                      onClick={() => void handleCancelOrRemoveDownload(job.job_id)}
                      className="px-2 py-0.5 rounded ch-btn"
                    >
                      {isActive ? "Cancel" : "Dismiss"}
                    </button>
                  </div>
                </div>
                {isActive && (
                  <div
                    className="h-1.5 rounded-full overflow-hidden"
                    style={{ backgroundColor: "var(--ch-bg)" }}
                  >
                    <div
                      className="h-full rounded-full transition-all duration-200"
                      style={{ width: `${pct}%`, backgroundColor: "var(--ch-accent)" }}
                    />
                  </div>
                )}
                {job.error && (
                  <div className="text-[var(--ch-err)] font-mono text-[11px]">{job.error}</div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    ) : null;

  const renderAddModal = () =>
    addModalOpen ? (
      <div
        className="fixed inset-0 z-50 flex items-center justify-center p-4"
        style={{ backgroundColor: "rgba(0,0,0,0.52)" }}
        onClick={(e) => {
          if (e.target === e.currentTarget) setAddModalOpen(false);
        }}
      >
        <div
          className="w-full max-w-2xl max-h-[85vh] overflow-y-auto rounded-xl border ch-divider p-5 space-y-4 text-xs"
          style={{ backgroundColor: "var(--ch-bg)" }}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold">Add / Download Model</h2>
            <button
              type="button"
              onClick={() => setAddModalOpen(false)}
              className="p-1.5 rounded-lg ch-btn"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <HfDownloaderPanel
            hfQuery={hfQuery}
            onHfQueryChange={setHfQuery}
            hfResults={hfResults}
            hfSelectedRepo={hfSelectedRepo}
            hfFiles={hfFiles}
            localRootInput={localRootInput}
            onLocalRootInputChange={setLocalRootInput}
            busyHf={busyHf}
            onHfSearch={() => void handleHfSearch()}
            onInspectHfRepo={(repoId) => void handleInspectHfRepo(repoId)}
            onDownloadHfFile={(filename) => void handleDownloadHfFile(filename)}
            onAddExternalRoot={() => void handleAddExternalRoot()}
          />

          {/* Family Lineage Hint */}
          <div className="ch-surface rounded-xl p-3.5 space-y-2">
            <div className="font-semibold">Model Family Grouping</div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Existing Family</span>
                <select
                  value={targetFamilyChoice}
                  onChange={(e) => setTargetFamilyChoice(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                >
                  <option value="auto">Auto-infer from headers / HF base_model</option>
                  {families.map((f) => (
                    <option key={f.family_id} value={f.family_id}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Or New Family Name</span>
                <input
                  type="text"
                  value={newFamilyName}
                  onChange={(e) => setNewFamilyName(e.target.value)}
                  placeholder="e.g. Qwen3 27B"
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                />
              </label>
            </div>
          </div>
        </div>
      </div>
    ) : null;
  // Helper to get best local benchmark decode speed for an artifact or family
  const bestPerfForArtifact = (art: ModelArtifact) => {
    const hits = matrixRows.filter(
      (r) => r.source !== "community" && artifactMatchesMatrixRow(art, r) && Number(r.decode_tps ?? 0) > 0,
    );
    if (!hits.length) return null;
    return hits.reduce((a, b) => (Number(b.decode_tps ?? 0) > Number(a.decode_tps ?? 0) ? b : a), hits[0]);
  };

  const activeFamily = selectedFamilyId
    ? families.find((f) => f.family_id === selectedFamilyId) ?? null
    : null;
  const activeVariant =
    activeFamily && selectedVariantId
      ? activeFamily.variants.find((v) => v.artifact_id === selectedVariantId) ?? null
      : null;

  if (activeFamily && activeVariant) {
    return (
      <VariantDetailView
        key={activeVariant.artifact_id}
        family={activeFamily}
        variant={activeVariant}
        configs={configs}
        engines={engines}
        templates={templates}
        loras={loras}
        matrixRows={matrixRows}
        roles={roles}
        modelStates={modelStates}
        onSelectFamily={onSelectFamily}
        onSelectVariant={onSelectVariant}
        onCreateConfigForVariant={onCreateConfigForVariant}
        onInspectConfig={onInspectConfig}
        onToggleStar={onToggleStar}
        onRenameConfig={onRenameConfig}
        onDuplicateConfig={onDuplicateConfig}
        onToggleLaunch={onToggleLaunch}
        onOpenCompanionModal={openCompanionModal}
        companionModal={renderCompanionModal()}
        addModal={renderAddModal()}
      />
    );
  }

  if (activeFamily) {
    return (
      <FamilyDetailView
        key={activeFamily.family_id}
        family={activeFamily}
        configs={configs}
        engines={engines}
        bestPerfForArtifact={bestPerfForArtifact}
        onSelectFamily={onSelectFamily}
        onSelectVariant={onSelectVariant}
        onOpenBenchmarksForFamily={onOpenBenchmarksForFamily}
        onAddQuant={(familyId) => {
          setTargetFamilyChoice(familyId);
          setAddModalOpen(true);
        }}
        onOpenCompanionModal={openCompanionModal}
        onDetachCompanion={(familyId, assetId) => void handleDetachCompanion(familyId, assetId)}
        templates={templates}
        onDeleteTemplate={(templateId) => void handleDeleteTemplate(templateId)}
        onImportTemplate={handleImportTemplate}
        roles={roles}
        onUpdateFamilyTags={(familyId, tags) => void handleUpdateFamilyTags(familyId, tags)}
        companionModal={renderCompanionModal()}
        addModal={renderAddModal()}
        downloadsTracker={renderDownloadsTracker()}
      />
    );
  }

  // ==================== LEVEL 1: MODEL FAMILIES OVERVIEW ====================
  const visibleFamilies = families.filter(
    (f) =>
      engineFilter === "all" ||
      f.variants.some((v) => compatibleEnginesForFormat(v.format, engines).includes(engineFilter)),
  );

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Models</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Model Families inferred from artifact headers and HF metadata (or <code>config/model_families.json</code> when present) — click a family to
            inspect quants, engines, and saved configs.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={scanning}
            onClick={handleScan}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs ch-btn"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${scanning ? "animate-spin" : ""}`} />
            {scanning ? "Scanning..." : "Rescan"}
          </button>
          <button
            type="button"
            onClick={() => {
              setTargetFamilyChoice("auto");
              setAddModalOpen(true);
            }}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium ch-btn-primary"
          >
            <Plus className="w-3.5 h-3.5" />
            Add / Download
          </button>
        </div>
      </div>

      {renderDownloadsTracker()}

      {engineFilter !== "all" && (
        <div className="flex items-center justify-between px-3.5 py-2 rounded-lg ch-surface text-xs">
          <span>
            Showing models compatible with <strong>{engineFilter}</strong>
          </span>
          <button
            type="button"
            onClick={onClearEngineFilter}
            className="underline"
            style={{ color: "var(--ch-accent)" }}
          >
            Clear filter
          </button>
        </div>
      )}

      {visibleFamilies.length === 0 ? (
        <div className="ch-card rounded-xl p-10 text-center space-y-3">
          <div className="text-sm font-semibold">No Model Families Indexed</div>
          <p className="text-xs text-[var(--ch-muted)] max-w-md mx-auto">
            Download a model from Hugging Face (with Xet acceleration through EgressWatchdog) or
            register an existing local model folder zero-copy.
          </p>
          <button
            type="button"
            onClick={() => setAddModalOpen(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium ch-btn-primary"
          >
            <Plus className="w-3.5 h-3.5" />
            Add / Download Model
          </button>
        </div>
      ) : (
        <div className="space-y-2.5">
          {visibleFamilies.map((fam) => {
            const cfgCount = configs.filter((s) =>
              fam.variants.some((v) => v.artifact_id === s.artifact_id),
            ).length;
            const famPerfs = fam.variants
              .map(bestPerfForArtifact)
              .filter((x): x is MatrixRow => x !== null);
            const bestTps = famPerfs.length
              ? Math.max(...famPerfs.map((r) => Number(r.decode_tps ?? 0)))
              : null;
            const repoUrl = hfRepoUrl(fam.hf_repo);

            return (
              <div
                key={fam.family_id}
                role="button"
                tabIndex={0}
                onClick={() => {
                  onSelectVariant(null);
                  onSelectFamily(fam.family_id);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectVariant(null);
                    onSelectFamily(fam.family_id);
                  }
                }}
                className="ch-card ch-card-interactive rounded-xl p-4 cursor-pointer flex flex-wrap items-center justify-between gap-4"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex items-center gap-2.5 flex-wrap">
                    <span className="font-semibold text-sm">{fam.name}</span>
                    {fam.arch && (
                      <span className="px-2 py-0.5 rounded-full text-xs ch-surface text-[var(--ch-muted)]">
                        {fam.arch}
                      </span>
                    )}
                    {fam.has_vision && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs ch-pill-ok">
                        <Eye className="w-3 h-3" />
                        Vision
                      </span>
                    )}
                    {fam.has_audio && (
                      <span className="px-2 py-0.5 rounded-full text-xs ch-pill-ok">Audio</span>
                    )}
                    {fam.variants.slice(0, 4).map((v) => (
                      <span
                        key={v.artifact_id}
                        className="px-2 py-0.5 rounded text-xs font-mono ch-surface"
                      >
                        {v.quant || v.format.toUpperCase()}
                      </span>
                    ))}
                    {repoUrl && (
                      <a
                        href={repoUrl}
                        target="_blank"
                        rel="noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 text-xs text-[var(--ch-muted)] hover:text-[var(--ch-accent)]"
                        title="Open Hugging Face repository"
                      >
                        HF <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>
                  <div className="text-xs text-[var(--ch-muted)]">{fam.origin}</div>
                </div>

                <div className="flex items-center gap-4 text-xs tnum shrink-0">
                  <div className="text-right">
                    <div className="font-semibold font-mono">
                      {fam.variants.length} quant{fam.variants.length === 1 ? "" : "s"} · {cfgCount}{" "}
                      config{cfgCount === 1 ? "" : "s"}
                    </div>
                    <div className="text-[var(--ch-muted)]">
                      {bestTps != null ? `Best ${bestTps.toFixed(1)} tok/s` : "Not benchmarked"}
                    </div>
                  </div>
                  <ChevronRight className="w-4 h-4 text-[var(--ch-muted)]" />
                </div>
              </div>
            );
          })}
        </div>
      )}

      {renderAddModal()}
    </div>
  );
}
