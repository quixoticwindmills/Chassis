import { Download, ExternalLink, FolderPlus, Search } from "lucide-react";
import { fmtBytesGiB } from "../../utils/format";

export interface HfDownloaderPanelProps {
  hfQuery: string;
  onHfQueryChange: (value: string) => void;
  hfResults: { repo_id: string; downloads?: number; likes?: number }[];
  hfSelectedRepo: string;
  hfFiles: { path: string; size?: number; size_bytes?: number }[];
  localRootInput: string;
  onLocalRootInputChange: (value: string) => void;
  busyHf: boolean;
  onHfSearch: () => void;
  onInspectHfRepo: (repoId: string) => void;
  onDownloadHfFile: (filename: string) => void;
  onAddExternalRoot: () => void;
}

export function HfDownloaderPanel({
  hfQuery,
  onHfQueryChange,
  hfResults,
  hfSelectedRepo,
  hfFiles,
  localRootInput,
  onLocalRootInputChange,
  busyHf,
  onHfSearch,
  onInspectHfRepo,
  onDownloadHfFile,
  onAddExternalRoot,
}: HfDownloaderPanelProps) {
  return (
    <>
          {/* Hugging Face Search & Downloader */}
          <div className="ch-card rounded-xl p-4 space-y-3">
            <div className="font-semibold text-sm">Hugging Face (EgressWatchdog)</div>
            <div className="flex gap-2">
              <input
                type="text"
                value={hfQuery}
                onChange={(e) => onHfQueryChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") onHfSearch();
                }}
                placeholder="Search models or paste owner/repo (e.g. bartowski/Qwen3-27B-GGUF)"
                className="flex-1 px-3 py-1.5 rounded-lg ch-btn font-mono"
              />
              <button
                type="button"
                disabled={busyHf}
                onClick={onHfSearch}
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
                      onClick={() => onInspectHfRepo(r.repo_id)}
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
                        onClick={() => onInspectHfRepo(r.repo_id)}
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
                            onClick={() => onDownloadHfFile(f.path)}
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
                onChange={(e) => onLocalRootInputChange(e.target.value)}
                placeholder="/mnt/models/gguf"
                className="flex-1 px-3 py-1.5 rounded-lg ch-btn font-mono"
              />
              <button
                type="button"
                onClick={onAddExternalRoot}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ch-btn"
              >
                <FolderPlus className="w-3.5 h-3.5" />
                Register Root
              </button>
            </div>
          </div>
    </>
  );
}
