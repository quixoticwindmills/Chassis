import { useEffect, useMemo, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { Copy, Play, Upload, X } from "lucide-react";
import { api } from "../api/client";
import type {
  ChassisRecipe,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  SettingsConfig,
  RunConfig,
} from "../types/chassis";
import { fmtCtx, fmtGiB } from "../utils/format";

interface BenchmarksPageProps {
  rows: MatrixRow[];
  communityRows: MatrixRow[];
  families: ModelFamily[];
  configs: RunConfig[];
  settings: SettingsConfig;
  engineFilter: string;
  familyFilter: string;
  onEngineFilterChange: (val: string) => void;
  onFamilyFilterChange: (val: string) => void;
  onImportCommunityRows: (rows: MatrixRow[]) => void;
  onOpenFamily: (familyId: string) => void;
  onApplyRecipeAsConfig: (recipe: ChassisRecipe, matchedArtifact: ModelArtifact, family?: ModelFamily) => Promise<void>;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

const colHelper = createColumnHelper<MatrixRow>();

export function BenchmarksPage({
  rows,
  communityRows,
  families,
  configs,
  engineFilter,
  familyFilter,
  onEngineFilterChange,
  onFamilyFilterChange,
  onImportCommunityRows,
  onOpenFamily,
  onApplyRecipeAsConfig,
  onRefreshAll,
  onToast,
}: BenchmarksPageProps) {
  const [viewMode, setViewMode] = useState<"focused" | "spreadsheet">("focused");
  const [tagFilter, setTagFilter] = useState<string>("all");
  const [showCommunity, setShowCommunity] = useState<boolean>(true);
  const [search, setSearch] = useState<string>("");
  const [sorting, setSorting] = useState<SortingState>([{ id: "decode_tps", desc: true }]);
  const [detailRow, setDetailRow] = useState<MatrixRow | null>(null);
  const [applyingRecipe, setApplyingRecipe] = useState(false);
  const [sweepModalOpen, setSweepModalOpen] = useState(false);
  const [sweepConfigId, setSweepConfigId] = useState<string>(configs[0]?.config_id ?? "");
  const [sweepMode, setSweepMode] = useState<"target_ctx" | "speed_floor" | "probe">("target_ctx");
  const [sweepSpeedFloorTps, setSweepSpeedFloorTps] = useState<string>("25");
  const [sweepProfile, setSweepProfile] = useState<string>("quick");
  const [importModalOpen, setImportModalOpen] = useState(false);
  const [importText, setImportText] = useState("");
  const [importFmt, setImportFmt] = useState<"csv" | "tsv" | "jsonl">("csv");
  const [activeRuns, setActiveRuns] = useState<
    { run_id: string; status: string; profile_name: string; config_id: string | null }[]
  >([]);
  const [pollTrigger, setPollTrigger] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | null = null;
    const poll = async () => {
      try {
        const runs = await api.getBenchmarkRuns(10);
        if (cancelled) return;
        const live = runs.filter((r) => r.status === "queued" || r.status === "running");
        setActiveRuns((prev) => {
          if (prev.length > 0 && live.length === 0) {
            void onRefreshAll();
          }
          return live;
        });
        if (live.length > 0) {
          timer = window.setTimeout(poll, 2500);
        }
      } catch {
        // ignore transient poll errors
      }
    };
    void poll();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [onRefreshAll, pollTrigger]);

  const combined = useMemo(() => {
    const localTagged = rows.map((r) => ({ ...r, source: "local" as const }));
    const commTagged = showCommunity
      ? communityRows.map((r) => ({ ...r, source: "community" as const }))
      : [];
    return [...localTagged, ...commTagged];
  }, [rows, communityRows, showCommunity]);

  const configForRow = (r: MatrixRow) =>
    configs.find((c) => r.artifact_sha256 && c.artifact_id === `sha256:${r.artifact_sha256}`) ??
    configs.find((c) => c.engine_component === String(r.engine ?? "") && c.display_name === String(r.model ?? ""));
  const allTags = [...new Set(configs.flatMap((c) => c.tags ?? []))].sort();

  const uniqueEngines = useMemo(
    () => Array.from(new Set(combined.map((r) => String(r.engine ?? "")).filter(Boolean))).sort(),
    [combined],
  );
  const uniqueModels = useMemo(
    () =>
      Array.from(
        new Set([
          ...families.map((f) => f.name),
          ...combined.map((r) => String(r.model ?? "")).filter(Boolean),
        ]),
      ).sort(),
    [combined, families],
  );

  const filtered = useMemo(() => {
    return combined.filter((r) => {
      if (engineFilter !== "all" && String(r.engine ?? "") !== engineFilter) return false;
      if (
        familyFilter !== "all" &&
        !String(r.model ?? "")
          .toLowerCase()
          .includes(familyFilter.toLowerCase())
      ) {
        return false;
      }
      if (tagFilter !== "all" && !(configForRow(r)?.tags ?? []).includes(tagFilter)) return false;
      if (search.trim()) {
        const hay = `${r.model ?? ""} ${r.quant ?? ""} ${r.engine ?? ""} ${r.gpu ?? ""} ${r.kv_quant ?? ""}`.toLowerCase();
        if (!hay.includes(search.trim().toLowerCase())) return false;
      }
      return true;
    });
  }, [combined, engineFilter, familyFilter, tagFilter, search, configs]);

  const columns = useMemo(
    () => [
      colHelper.accessor("model", { header: "Model" }),
      colHelper.accessor("quant", { header: "Quant" }),
      colHelper.accessor("engine", { header: "Engine" }),
      colHelper.accessor("gpu", { header: "GPU" }),
      colHelper.accessor("n_ctx", {
        header: "Ctx",
        cell: (info) => (info.getValue() ? fmtCtx(Number(info.getValue())) : "—"),
      }),
      colHelper.accessor("kv_quant", { header: "KV" }),
      colHelper.accessor("cold_ttft_ms", {
        header: "TTFT",
        cell: (info) => (info.getValue() != null ? `${Math.round(Number(info.getValue()))}ms` : "—"),
      }),
      colHelper.accessor("prefill_tps", {
        header: "Prefill",
        cell: (info) => (info.getValue() != null ? `${Math.round(Number(info.getValue()))}` : "—"),
      }),
      colHelper.accessor("decode_tps", {
        header: "Decode",
        cell: (info) => (info.getValue() != null ? Number(info.getValue()).toFixed(1) : "—"),
      }),
      colHelper.accessor("peak_vram_mib", {
        header: "VRAM",
        cell: (info) => (info.getValue() != null ? `${fmtGiB(Number(info.getValue()))}G` : "—"),
      }),
      colHelper.accessor("toks_per_watt", {
        header: "t/s/W",
        cell: (info) => (info.getValue() != null ? Number(info.getValue()).toFixed(2) : "—"),
      }),
    ],
    [],
  );

  const table = useReactTable({
    data: filtered,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  const sortedRows = table.getRowModel().rows.map((r) => r.original);
  const maxDecode = Math.max(...sortedRows.map((r) => Number(r.decode_tps ?? 0)), 1);
  const maxPrefill = Math.max(...sortedRows.map((r) => Number(r.prefill_tps ?? 0)), 1);
  const topDecode = sortedRows.reduce<MatrixRow | null>(
    (best, r) => (Number(r.decode_tps ?? 0) > Number(best?.decode_tps ?? -1) ? r : best),
    null,
  );
  const topPrefill = sortedRows.reduce<MatrixRow | null>(
    (best, r) => (Number(r.prefill_tps ?? 0) > Number(best?.prefill_tps ?? -1) ? r : best),
    null,
  );
  const topEff = sortedRows.reduce<MatrixRow | null>(
    (best, r) => (Number(r.toks_per_watt ?? 0) > Number(best?.toks_per_watt ?? -1) ? r : best),
    null,
  );

  const hasActiveFilters =
    engineFilter !== "all" || familyFilter !== "all" || tagFilter !== "all" || Boolean(search.trim());

  const handleCopyTsv = async () => {
    try {
      const tsv = await api.getMatrixTsv();
      await navigator.clipboard.writeText(tsv);
      onToast("Copied Performance Matrix as TSV (ready for Sheets/Excel)");
    } catch {
      onToast("Exported TSV ready");
    }
  };

  const handleStartSweep = async () => {
    const target = sweepConfigId || configs[0]?.config_id;
    if (!target) {
      onToast("Create a Config first before running a benchmark sweep.");
      return;
    }
    try {
      const parsedFloor =
        sweepMode === "speed_floor" && sweepSpeedFloorTps.trim()
          ? Number(sweepSpeedFloorTps)
          : null;
      const res = await api.startBenchmarkRun(
        target,
        sweepProfile,
        sweepMode,
        parsedFloor != null && Number.isFinite(parsedFloor) && parsedFloor > 0 ? parsedFloor : null,
      );
      setSweepModalOpen(false);
      setActiveRuns((prev) => [
        { run_id: res.run_id, status: res.status, profile_name: sweepProfile, config_id: target },
        ...prev.filter((r) => r.run_id !== res.run_id),
      ]);
      setPollTrigger((n) => n + 1);
      await onRefreshAll();
      onToast(`Queued ${sweepProfile} ${sweepMode} run (${res.run_id}) for ${target}`);
    } catch (err) {
      onToast(`Sweep failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleImportSheet = async () => {
    if (!importText.trim()) return;
    try {
      const res = await api.importMatrix(importText, importFmt);
      onImportCommunityRows(res.rows);
      setImportModalOpen(false);
      setImportText("");
      onToast(`Imported ${res.count} external benchmark rows`);
    } catch (err) {
      onToast(`Import failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="space-y-5">
      {/* Active Benchmark Runs Banner */}
      {activeRuns.length > 0 && (
        <div className="ch-card rounded-xl p-3.5 space-y-2 text-xs">
          <div className="font-semibold">Active Benchmark Runs</div>
          {activeRuns.map((run) => (
            <div
              key={run.run_id}
              className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg ch-surface"
            >
              <div className="flex items-center gap-2">
                <span className="px-2 py-0.5 rounded-full text-[11px] ch-pill-warn font-medium">
                  {run.status}
                </span>
                <span className="font-mono">{run.run_id}</span>
                <span className="text-[var(--ch-muted)]">
                  {run.config_id ?? "config"} · {run.profile_name}
                </span>
              </div>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await api.cancelBenchmarkRun(run.run_id);
                    onToast(`Cancel requested for ${run.run_id}`);
                    const runs = await api.getBenchmarkRuns(10);
                    setActiveRuns(runs.filter((r) => r.status === "queued" || r.status === "running"));
                  } catch (err) {
                    onToast(`Cancel failed: ${err instanceof Error ? err.message : String(err)}`);
                  }
                }}
                className="px-2.5 py-1 rounded-lg ch-btn text-red-400"
              >
                Cancel
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Benchmarks</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Empirical decode, prefill &amp; efficiency runs across models, quants, and engines.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div
            className="flex items-center p-0.5 rounded-lg border ch-divider"
            style={{ backgroundColor: "var(--ch-surface)" }}
          >
            <button
              type="button"
              onClick={() => setViewMode("focused")}
              className={`px-2.5 py-1 rounded-md ${
                viewMode === "focused" ? "ch-card font-semibold" : "text-[var(--ch-muted)]"
              }`}
            >
              Focused
            </button>
            <button
              type="button"
              onClick={() => setViewMode("spreadsheet")}
              className={`px-2.5 py-1 rounded-md ${
                viewMode === "spreadsheet" ? "ch-card font-semibold" : "text-[var(--ch-muted)]"
              }`}
            >
              Spreadsheet
            </button>
          </div>
          <button
            type="button"
            onClick={() => setImportModalOpen(true)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
          >
            <Upload className="w-3.5 h-3.5" />
            Import
          </button>
          <button
            type="button"
            onClick={handleCopyTsv}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
          >
            <Copy className="w-3.5 h-3.5" />
            Copy TSV
          </button>
          <button
            type="button"
            onClick={() => {
              setSweepConfigId(configs[0]?.config_id ?? "");
              setSweepModalOpen(true);
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ch-btn-primary"
          >
            <Play className="w-3 h-3 fill-current" />
            New Sweep
          </button>
        </div>
      </div>

      {/* Top 3 Spotlights */}
      {sortedRows.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 tnum">
          <div className="ch-card rounded-xl p-3.5">
            <div className="text-xs text-[var(--ch-muted)]">Fastest Decode</div>
            <div className="text-xl font-semibold font-mono mt-0.5">
              {topDecode?.decode_tps ? Number(topDecode.decode_tps).toFixed(1) : "—"}{" "}
              <span className="text-xs font-normal text-[var(--ch-muted)]">tok/s</span>
            </div>
            <div className="text-xs text-[var(--ch-muted)] mt-0.5 truncate">
              {String(topDecode?.model ?? "—")} · {String(topDecode?.engine ?? "")}
            </div>
          </div>
          <div className="ch-card rounded-xl p-3.5">
            <div className="text-xs text-[var(--ch-muted)]">Fastest Prefill</div>
            <div className="text-xl font-semibold font-mono mt-0.5">
              {topPrefill?.prefill_tps ? Math.round(Number(topPrefill.prefill_tps)).toLocaleString() : "—"}{" "}
              <span className="text-xs font-normal text-[var(--ch-muted)]">tok/s</span>
            </div>
            <div className="text-xs text-[var(--ch-muted)] mt-0.5 truncate">
              {String(topPrefill?.model ?? "—")} ·{" "}
              {topPrefill?.cold_ttft_ms ? `${Math.round(Number(topPrefill.cold_ttft_ms))}ms TTFT` : ""}
            </div>
          </div>
          <div className="ch-card rounded-xl p-3.5">
            <div className="text-xs text-[var(--ch-muted)]">Best Efficiency</div>
            <div className="text-xl font-semibold font-mono mt-0.5">
              {topEff?.toks_per_watt ? Number(topEff.toks_per_watt).toFixed(2) : "—"}{" "}
              <span className="text-xs font-normal text-[var(--ch-muted)]">tok/s/W</span>
            </div>
            <div className="text-xs text-[var(--ch-muted)] mt-0.5 truncate">
              {String(topEff?.model ?? "—")} · {String(topEff?.engine ?? "")}
            </div>
          </div>
        </div>
      )}

      {/* Clean Easy Filter Bar (Engine, Model Family, Tag, Search, Community) */}
      <div className="ch-card rounded-xl p-3 flex flex-wrap items-center gap-2.5 text-xs">
        <select
          aria-label="Filter by Model Family"
          value={familyFilter}
          onChange={(e) => onFamilyFilterChange(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg ch-btn"
        >
          <option value="all">All Models</option>
          {uniqueModels.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by Engine"
          value={engineFilter}
          onChange={(e) => onEngineFilterChange(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg ch-btn"
        >
          <option value="all">All Engines</option>
          {uniqueEngines.map((eng) => (
            <option key={eng} value={eng}>
              {eng}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by Tag"
          value={tagFilter}
          onChange={(e) => setTagFilter(e.target.value)}
          className="px-2.5 py-1.5 rounded-lg ch-btn"
        >
          <option value="all">All Tags</option>
          {allTags.map((tag) => (
            <option key={tag} value={tag}>
              {tag}
            </option>
          ))}
        </select>

        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search quant, GPU, KV..."
          className="px-2.5 py-1.5 rounded-lg ch-btn flex-1 min-w-[150px]"
        />

        {communityRows.length > 0 && (
          <label className="inline-flex items-center gap-1.5 cursor-pointer text-[var(--ch-muted)]">
            <input
              type="checkbox"
              checked={showCommunity}
              onChange={(e) => setShowCommunity(e.target.checked)}
              style={{ accentColor: "var(--ch-accent)" }}
            />
            Community ({communityRows.length})
          </label>
        )}

        {hasActiveFilters && (
          <button
            type="button"
            onClick={() => {
              onEngineFilterChange("all");
              onFamilyFilterChange("all");
              setTagFilter("all");
              setSearch("");
            }}
            className="underline ml-auto"
            style={{ color: "var(--ch-accent)" }}
          >
            Clear filters
          </button>
        )}
      </div>

      {/* Table */}
      {sortedRows.length === 0 ? (
        <div className="ch-card rounded-xl p-10 text-center space-y-2">
          <div className="text-sm font-semibold">No Benchmark Runs Match</div>
          <p className="text-xs text-[var(--ch-muted)]">
            Run a pause-isolated quick sweep on any Config or import a community CSV/TSV
            sheet to compare side by side.
          </p>
        </div>
      ) : viewMode === "focused" ? (
        <div className="ch-card rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr
                  className="border-b ch-divider text-[var(--ch-muted)]"
                  style={{ backgroundColor: "var(--ch-surface)" }}
                >
                  <th className="px-3 py-2.5 font-medium">Model &amp; Quant</th>
                  <th className="px-2.5 py-2.5 font-medium">Engine &amp; Setup</th>
                  <th className="px-2.5 py-2.5 font-medium whitespace-nowrap">Decode</th>
                  <th className="px-2.5 py-2.5 font-medium whitespace-nowrap">Prefill / TTFT</th>
                  <th className="px-2.5 py-2.5 font-medium text-right whitespace-nowrap">VRAM / Eff.</th>
                  <th className="px-3 py-2.5 font-medium text-right whitespace-nowrap">Sanity</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map((r, idx) => {
                  const matchedConfig = configForRow(r);
                  const role = { color: "#60a5fa", label: matchedConfig?.display_name || "Config" };
                  const dec = Number(r.decode_tps ?? 0);
                  const pre = Number(r.prefill_tps ?? 0);
                  const decW = Math.round((dec / maxDecode) * 100);
                  const preW = Math.round((pre / maxPrefill) * 100);
                  return (
                    <tr
                      key={idx}
                      onClick={() => setDetailRow(r)}
                      className="matrix-row cursor-pointer"
                    >
                      <td className="px-4 py-3" style={{ borderLeft: `3px solid ${role.color}` }}>
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-semibold text-sm">{String(r.model ?? "—")}</span>
                          {r.source === "community" && (
                            <span className="px-1.5 py-0.5 rounded ch-surface text-[var(--ch-muted)]">
                              Community
                            </span>
                          )}
                        </div>
                        <div className="text-[var(--ch-muted)] mt-0.5">{String(r.quant ?? "—")}</div>
                      </td>
                      <td className="px-3 py-3">
                        <div className="font-medium">{String(r.engine ?? "—")}</div>
                        <div className="tnum text-[var(--ch-muted)] mt-0.5">
                          {String(r.gpu ?? "—")} · {fmtCtx(Number(r.n_ctx ?? 0))} · KV{" "}
                          {String(r.kv_quant ?? "—")}
                        </div>
                      </td>
                      <td className="px-2.5 py-3 tnum whitespace-nowrap">
                        <div className="text-sm font-semibold font-mono mb-1">
                          {dec > 0 ? dec.toFixed(1) : "—"}{" "}
                          <span className="text-xs font-normal text-[var(--ch-muted)]">t/s</span>
                        </div>
                        <div
                          className="h-1.5 w-24 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--ch-surface)" }}
                        >
                          <div
                            className="h-full rounded-full"
                            style={{ width: `${decW}%`, backgroundColor: role.color }}
                          />
                        </div>
                      </td>
                      <td className="px-2.5 py-3 tnum whitespace-nowrap">
                        <div className="flex items-center justify-between gap-2.5 mb-1 font-mono">
                          <span className="font-semibold">
                            {pre > 0 ? Math.round(pre).toLocaleString() : "—"}
                          </span>
                          <span className="text-[var(--ch-muted)] text-[11px]">
                            {r.cold_ttft_ms ? `${Math.round(Number(r.cold_ttft_ms))}ms` : ""}
                          </span>
                        </div>
                        <div
                          className="h-1.5 w-28 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--ch-surface)" }}
                        >
                          <div
                            className="h-full rounded-full opacity-75"
                            style={{ width: `${preW}%`, backgroundColor: role.color }}
                          />
                        </div>
                      </td>
                      <td className="px-2.5 py-3 text-right tnum font-mono whitespace-nowrap">
                        <div>
                          {r.peak_vram_mib ? `${fmtGiB(Number(r.peak_vram_mib))} GB` : "—"}
                        </div>
                        <div className="text-[var(--ch-muted)]">
                          {r.toks_per_watt ? `${Number(r.toks_per_watt).toFixed(2)} t/s/W` : "—"}
                        </div>
                      </td>
                      <td className="px-3 py-3 text-right whitespace-nowrap">
                        {r.sanity_pass === false || r.sanity_pass === 0 ? (
                          <span className="px-2 py-0.5 rounded-full font-medium ch-pill-err">
                            Fail
                          </span>
                        ) : (
                          <span style={{ color: "var(--ch-success)" }}>✓ Pass</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="ch-card rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs tnum">
              <thead>
                {table.getHeaderGroups().map((hg) => (
                  <tr
                    key={hg.id}
                    className="border-b ch-divider text-[var(--ch-muted)]"
                    style={{ backgroundColor: "var(--ch-surface)" }}
                  >
                    {hg.headers.map((header) => (
                      <th
                        key={header.id}
                        onClick={header.column.getToggleSortingHandler()}
                        className="px-3 py-2.5 font-medium cursor-pointer select-none whitespace-nowrap"
                      >
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        {header.column.getIsSorted() === "desc"
                          ? " ↓"
                          : header.column.getIsSorted() === "asc"
                            ? " ↑"
                            : ""}
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>
              <tbody className="font-mono">
                {table.getRowModel().rows.map((row) => (
                  <tr
                    key={row.id}
                    onClick={() => setDetailRow(row.original)}
                    className="matrix-row cursor-pointer"
                  >
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id} className="px-3 py-2 whitespace-nowrap">
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {detailRow && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ backgroundColor: "rgba(0,0,0,0.5)" }}
          onClick={(e) => {
            if (e.target === e.currentTarget) setDetailRow(null);
          }}
        >
          <div
            className="w-full max-w-xl rounded-xl border ch-divider p-5 space-y-4 text-xs"
            style={{ backgroundColor: "var(--ch-bg)" }}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold">
                  {String(detailRow.model ?? "—")} · {String(detailRow.quant ?? "")}
                </h2>
                <div className="text-[var(--ch-muted)] mt-0.5">
                  {String(detailRow.engine ?? "")} · {String(detailRow.gpu ?? "")}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setDetailRow(null)}
                className="p-1.5 rounded-lg ch-btn"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 tnum font-mono">
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Decode</div>
                <div className="text-sm font-semibold mt-0.5">
                  {detailRow.decode_tps ? `${Number(detailRow.decode_tps).toFixed(1)} t/s` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Prefill</div>
                <div className="text-sm font-semibold mt-0.5">
                  {detailRow.prefill_tps ? `${Math.round(Number(detailRow.prefill_tps))} t/s` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Peak VRAM</div>
                <div className="text-sm font-semibold mt-0.5">
                  {detailRow.peak_vram_mib ? `${fmtGiB(Number(detailRow.peak_vram_mib))} GB` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Efficiency</div>
                <div className="text-sm font-semibold mt-0.5">
                  {detailRow.toks_per_watt ? `${Number(detailRow.toks_per_watt).toFixed(2)} t/s/W` : "—"}
                </div>
              </div>
            </div>
            <div className="text-[var(--ch-muted)] space-y-1">
              <div>
                Context: <code>{String(detailRow.n_ctx ?? "—")}</code> · KV:{" "}
                <code>{String(detailRow.kv_quant ?? "—")}</code> · Offload:{" "}
                <code>{String(detailRow.offload_mode ?? "—")}</code>
              </div>
              <div>
                Quality shortcuts: <code>{String(detailRow.quality_shortcuts || "none")}</code>
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t ch-divider">
              {(() => {
                const fam = families.find(
                  (f) =>
                    f.name.toLowerCase() === String(detailRow.model ?? "").toLowerCase() ||
                    f.variants.some((v) => v.sha256 === detailRow.artifact_sha256),
                );
                const matchedVariant =
                  fam?.variants.find(
                    (v) =>
                      (detailRow.artifact_sha256 && v.sha256.startsWith(String(detailRow.artifact_sha256))) ||
                      (detailRow.quant &&
                        (v.quant ?? "").toLowerCase() === String(detailRow.quant).toLowerCase()),
                  ) ?? fam?.variants[0];
                return (
                  <>
                    {fam ? (
                      <button
                        type="button"
                        onClick={() => {
                          setDetailRow(null);
                          onOpenFamily(fam.family_id);
                        }}
                        className="underline"
                        style={{ color: "var(--ch-accent)" }}
                      >
                        Open Model Page →
                      </button>
                    ) : (
                      <span />
                    )}
                    <div className="flex items-center gap-2">
                      {matchedVariant && (
                        <button
                          type="button"
                          disabled={applyingRecipe}
                          onClick={async () => {
                            setApplyingRecipe(true);
                            try {
                              const recipe = await api.buildRecipeFromRow(detailRow);
                              await onApplyRecipeAsConfig(recipe, matchedVariant, fam);
                              setDetailRow(null);
                            } catch (err) {
                              onToast(
                                `Apply recipe failed: ${err instanceof Error ? err.message : String(err)}`,
                              );
                            } finally {
                              setApplyingRecipe(false);
                            }
                          }}
                          className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
                        >
                          {applyingRecipe ? "Applying..." : "Apply as Config"}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          handleCopyTsv();
                          setDetailRow(null);
                        }}
                        className="px-3 py-1.5 rounded-lg ch-btn"
                      >
                        Copy TSV
                      </button>
                    </div>
                  </>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* New Sweep Modal */}
      {sweepModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ backgroundColor: "rgba(0,0,0,0.5)" }}
          onClick={(e) => {
            if (e.target === e.currentTarget) setSweepModalOpen(false);
          }}
        >
          <div
            className="w-full max-w-md rounded-xl border ch-divider p-5 space-y-4 text-xs"
            style={{ backgroundColor: "var(--ch-bg)" }}
          >
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold">Launch Pause-Isolated Sweep</h2>
              <button
                type="button"
                onClick={() => setSweepModalOpen(false)}
                className="p-1.5 rounded-lg ch-btn"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Config</span>
              <select
                value={sweepConfigId}
                onChange={(e) => setSweepConfigId(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                {configs.map((s) => (
                  <option key={s.config_id} value={s.config_id}>
                    {s.display_name || s.config_id}
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Mode</span>
              <select
                value={sweepMode}
                onChange={(e) =>
                  setSweepMode(e.target.value as "target_ctx" | "speed_floor" | "probe")
                }
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="target_ctx">target_ctx (optimize speed at fixed context)</option>
                <option value="speed_floor">speed_floor (max context above tok/s floor)</option>
                <option value="probe">probe (binary-search max usable context &amp; calibrate)</option>
              </select>
            </label>
            {sweepMode === "speed_floor" && (
              <label className="block space-y-1">
                <span className="text-[var(--ch-muted)]">Speed Floor (decode tok/s)</span>
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={sweepSpeedFloorTps}
                  onChange={(e) => setSweepSpeedFloorTps(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              </label>
            )}
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Profile</span>
              <select
                value={sweepProfile}
                onChange={(e) => setSweepProfile(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="quick">quick (1–3 min · smoke &amp; calibration)</option>
                <option value="reasonable">reasonable (8–15 min · standard tuning)</option>
                <option value="exhaustive">exhaustive (30–90+ min · full matrix)</option>
              </select>
            </label>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setSweepModalOpen(false)}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleStartSweep}
                className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
              >
                Start Sweep
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Import Community Sheet Modal */}
      {importModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ backgroundColor: "rgba(0,0,0,0.5)" }}
          onClick={(e) => {
            if (e.target === e.currentTarget) setImportModalOpen(false);
          }}
        >
          <div
            className="w-full max-w-lg rounded-xl border ch-divider p-5 space-y-4 text-xs"
            style={{ backgroundColor: "var(--ch-bg)" }}
          >
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold">Import External Matrix Sheet</h2>
              <button
                type="button"
                onClick={() => setImportModalOpen(false)}
                className="p-1.5 rounded-lg ch-btn"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex gap-2">
              {(["csv", "tsv", "jsonl"] as const).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => setImportFmt(fmt)}
                  className={`px-2.5 py-1 rounded-lg uppercase font-mono ${
                    importFmt === fmt ? "ch-btn-primary" : "ch-btn"
                  }`}
                >
                  {fmt}
                </button>
              ))}
            </div>
            <textarea
              rows={6}
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder="Paste CSV, TSV, or JSONL rows exported from Chassis..."
              className="w-full p-2.5 rounded-lg ch-btn font-mono"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setImportModalOpen(false)}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleImportSheet}
                className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
              >
                Import Rows
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
