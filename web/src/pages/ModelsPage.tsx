import { useEffect, useRef, useState } from "react";
import {
  ChevronRight,
  Download,
  ExternalLink,
  Eye,
  FolderPlus,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api/client";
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
  SlotConfig,
} from "../types/chassis";
import {
  compatibleEnginesForFormat,
  estimateClientMemory,
  findRole,
  fmtBytesGiB,
  fmtCtx,
  fmtGiB,
  hfFileUrl,
  hfRepoUrl,
} from "../utils/format";
import { SlotCard } from "../components/SlotCard";

interface ModelsPageProps {
  families: ModelFamily[];
  slots: SlotConfig[];
  engines: EngineSummary[];
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  matrixRows: MatrixRow[];
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  routerStatus: RouterStatus | null;
  wsDownloads?: Record<string, DownloadJob>;
  selectedFamilyId: string | null;
  selectedVariantId: string | null;
  engineFilter: string;
  onSelectFamily: (familyId: string | null) => void;
  onSelectVariant: (variantId: string | null) => void;
  onClearEngineFilter: () => void;
  onRefreshAll: () => Promise<void>;
  onCreateConfigForVariant: (family: ModelFamily, variant: ModelArtifact) => Promise<void>;
  onInspectSlot: (slotId: string, tab: "overview" | "modify") => void;
  onToggleStar: (slot: SlotConfig) => void;
  onDuplicateSlot: (slot: SlotConfig) => void;
  onToggleLaunch: (slot: SlotConfig, currentlyLoaded: boolean) => void;
  onOpenBenchmarksForFamily: (familyName: string) => void;
  onToast: (msg: string) => void;
}

export function ModelsPage({
  families,
  slots,
  engines,
  templates,
  loras,
  matrixRows,
  hardware,
  settings,
  roles,
  routerStatus,
  wsDownloads,
  selectedFamilyId,
  selectedVariantId,
  engineFilter,
  onSelectFamily,
  onSelectVariant,
  onClearEngineFilter,
  onRefreshAll,
  onCreateConfigForVariant,
  onInspectSlot,
  onToggleStar,
  onDuplicateSlot,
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

  const openCompanionModal = (fam: ModelFamily, preselectVariant = "all") => {
    setCompanionModalFamily(fam);
    setCompanionKind("mmproj");
    setCompanionPath("");
    setCompanionVariantId(preselectVariant);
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
              Attach mmproj / Media — {companionModalFamily.name}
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

  const gpus = hardware?.gpus ?? [];
  const targetRam = hardware?.host_memory.ram_usable_mib ?? 65536;
  const activeMode = roles?.active_mode ?? "daily_driver";
  const activePins = roles?.modes[activeMode]?.roles ?? {};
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

          {/* Hugging Face Search & Downloader */}
          <div className="ch-card rounded-xl p-4 space-y-3">
            <div className="font-semibold text-sm">Hugging Face (EgressWatchdog)</div>
            <div className="flex gap-2">
              <input
                type="text"
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleHfSearch();
                }}
                placeholder="Search models or paste owner/repo (e.g. bartowski/Qwen3-27B-GGUF)"
                className="flex-1 px-3 py-1.5 rounded-lg ch-btn font-mono"
              />
              <button
                type="button"
                disabled={busyHf}
                onClick={handleHfSearch}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ch-btn-primary"
              >
                <Search className="w-3.5 h-3.5" />
                {busyHf ? "Searching..." : "Search"}
              </button>
            </div>

            {hfResults.length > 0 && (
              <div className="max-h-36 overflow-y-auto space-y-1">
                {hfResults.slice(0, 8).map((r) => (
                  <div
                    key={r.repo_id}
                    className="flex items-center justify-between px-2.5 py-1.5 rounded-lg ch-surface"
                  >
                    <button
                      type="button"
                      onClick={() => handleInspectHfRepo(r.repo_id)}
                      className="font-mono text-left hover:underline"
                    >
                      {r.repo_id}
                    </button>
                    <div className="flex items-center gap-2">
                      <a
                        href={`https://huggingface.co/${r.repo_id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[var(--ch-muted)] hover:text-[var(--ch-accent)]"
                      >
                        <ExternalLink className="w-3 h-3" />
                      </a>
                      <button
                        type="button"
                        onClick={() => handleInspectHfRepo(r.repo_id)}
                        className="text-[var(--ch-accent)] underline"
                      >
                        Files
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {hfFiles.length > 0 && (
              <div className="space-y-1.5 pt-2 border-t ch-divider">
                <div className="font-medium text-[var(--ch-muted)]">
                  Files in <code>{hfSelectedRepo}</code>
                </div>
                <div className="max-h-40 overflow-y-auto space-y-1">
                  {hfFiles.map((f) => {
                    const sizeBytes = f.size_bytes ?? f.size;
                    return (
                      <div
                        key={f.path}
                        className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg ch-surface"
                      >
                        <span className="font-mono truncate">{f.path}</span>
                        <div className="flex items-center gap-2 shrink-0">
                          {sizeBytes != null && sizeBytes > 0 && (
                            <span className="font-mono text-[var(--ch-muted)]">
                              {fmtBytesGiB(sizeBytes)} GB
                            </span>
                          )}
                          <button
                            type="button"
                            onClick={() => handleDownloadHfFile(f.path)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded ch-btn-primary"
                          >
                            <Download className="w-3 h-3" />
                            Download
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Zero-Copy External Folder */}
          <div className="ch-card rounded-xl p-4 space-y-2.5">
            <div className="font-semibold text-sm">Zero-Copy External Model Folder</div>
            <p className="text-[var(--ch-muted)]">
              Register an existing read-only directory of GGUF / .basalt / .ninfer / EXL3 weights
              without copying or moving files.
            </p>
            <div className="flex gap-2">
              <input
                type="text"
                value={localRootInput}
                onChange={(e) => setLocalRootInput(e.target.value)}
                placeholder="/mnt/models/gguf"
                className="flex-1 px-3 py-1.5 rounded-lg ch-btn font-mono"
              />
              <button
                type="button"
                onClick={handleAddExternalRoot}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ch-btn"
              >
                <FolderPlus className="w-3.5 h-3.5" />
                Register Root
              </button>
            </div>
          </div>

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
      (r) => r.source !== "community" && r.artifact_sha256 === art.sha256 && Number(r.decode_tps ?? 0) > 0,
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

  // ==================== LEVEL 3: VARIANT DETAIL PAGE ====================
  if (activeFamily && activeVariant) {
    const varSlots = slots.filter((s) => s.artifact_id === activeVariant.artifact_id);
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
            Create Launch Config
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
                onClick={() => openCompanionModal(activeFamily, activeVariant.artifact_id)}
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
                    No compatible LoRAs, mmproj/vision, audio, or drafter files linked yet.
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

        {/* Saved Launch Configs for this exact Variant */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Saved Launch Configs ({varSlots.length})</h2>
            <button
              type="button"
              onClick={() => onCreateConfigForVariant(activeFamily, activeVariant)}
              className="text-xs underline"
              style={{ color: "var(--ch-accent)" }}
            >
              + Create Config
            </button>
          </div>
          {varSlots.length === 0 ? (
            <div className="ch-surface rounded-xl p-6 text-center text-xs text-[var(--ch-muted)]">
              No saved Launch Configs for this quant yet.
            </div>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
              {varSlots.map((slot) => {
                const role = findRole(settings.role_definitions, slot.role_id);
                const poolVram =
                  slot.placement.gpus.reduce((acc, b) => {
                    const g = gpus.find((x) => x.pool === b.pool || x.gpu_uuid === b.gpu_uuid);
                    return acc + (g?.vram_usable_mib ?? 24576);
                  }, 0) ||
                  gpus[0]?.vram_usable_mib ||
                  24576;
                const st = modelStates[slot.slot_id];
                const isLoaded = st === "ready" || st === "running" || st === "starting";
                const matchingBench = matrixRows.filter(
                  (r) =>
                    r.source !== "community" &&
                    r.engine === slot.engine_component &&
                    (activeVariant.sha256 ? r.artifact_sha256 === activeVariant.sha256 : true),
                );
                const measuredDecodeTps = matchingBench.length
                  ? Math.max(...matchingBench.map((r) => Number(r.decode_tps ?? 0)))
                  : null;
                return (
                  <SlotCard
                    key={slot.slot_id}
                    slot={slot}
                    role={role}
                    artifact={activeVariant}
                    memorySim={estimateClientMemory(
                      activeVariant,
                      slot,
                      poolVram,
                      targetRam,
                      engines.find((e) => e.id === slot.engine_component),
                    )}
                    isLoaded={isLoaded}
                    isPinnedRole={Boolean(role.api_exposed && activePins[role.id] === slot.slot_id)}
                    measuredDecodeTps={measuredDecodeTps}
                    onInspect={onInspectSlot}
                    onToggleStar={onToggleStar}
                    onDuplicate={onDuplicateSlot}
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
                        {b.decode_tps ? `${Number(b.decode_tps).toFixed(1)} t/s` : "—"}
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        {b.prefill_tps ? `${Math.round(Number(b.prefill_tps))} t/s` : "—"}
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
        {renderCompanionModal()}
        {renderAddModal()}
      </div>
    );
  }

  // ==================== LEVEL 2: MODEL FAMILY PAGE (Quant/Version Table) ====================
  if (activeFamily) {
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
              onClick={() => {
                setTargetFamilyChoice(activeFamily.family_id);
                setAddModalOpen(true);
              }}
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
                  const cfgCount = slots.filter((s) => s.artifact_id === v.artifact_id).length;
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
              onClick={() => openCompanionModal(activeFamily)}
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
                          onClick={() => handleDetachCompanion(activeFamily.family_id, c.asset_id)}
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

        {renderDownloadsTracker()}
        {renderCompanionModal()}
        {renderAddModal()}
      </div>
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
            Model Families grouped via <code>config/model_families.json</code> — click a family to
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
            const cfgCount = slots.filter((s) =>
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
                      {bestTps != null ? `Best ${bestTps.toFixed(1)} t/s` : "Not benchmarked"}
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
