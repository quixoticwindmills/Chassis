import type { RefObject } from "react";
import { ArrowDownWideNarrow, ArrowUpNarrowWide, RotateCcw, Search, Star } from "lucide-react";
import type { ApiRole, RunConfig } from "../../types/chassis";
import { findRoleByTag, resolveRoleColor } from "../../utils/format";
import type { GpuFilter, SortDir, SortKey, StatusFilter } from "./types";

export interface SavedConfigsSectionProps {
  sectionRef: RefObject<HTMLElement | null>;
  filteredAndSortedConfigs: RunConfig[];
  configs: RunConfig[];
  tagFilter: string;
  familyFilter: string;
  engineFilter: string;
  gpuFilter: GpuFilter;
  statusFilter: StatusFilter;
  search: string;
  sortKey: SortKey;
  sortDir: SortDir;
  hasActiveFilters: boolean;
  availableFamilies: [string, string][];
  availableEngines: string[];
  roleTags: string[];
  customTags: string[];
  apiRoles: ApiRole[];
  renderCard: (config: RunConfig) => React.ReactNode;
  onUpdateSortKey: (next: SortKey) => void;
  onToggleSortDir: () => void;
  onFamilyFilterChange: (next: string) => void;
  onEngineFilterChange: (next: string) => void;
  onGpuFilterChange: (next: GpuFilter) => void;
  onStatusFilterChange: (next: StatusFilter) => void;
  onSearchChange: (next: string) => void;
  onTagFilterChange: (next: string) => void;
  onResetFilters: () => void;
}

export function SavedConfigsSection({
  sectionRef,
  filteredAndSortedConfigs,
  configs,
  tagFilter,
  familyFilter,
  engineFilter,
  gpuFilter,
  statusFilter,
  search,
  sortKey,
  sortDir,
  hasActiveFilters,
  availableFamilies,
  availableEngines,
  roleTags,
  customTags,
  apiRoles,
  renderCard,
  onUpdateSortKey,
  onToggleSortDir,
  onFamilyFilterChange,
  onEngineFilterChange,
  onGpuFilterChange,
  onStatusFilterChange,
  onSearchChange,
  onTagFilterChange,
  onResetFilters,
}: SavedConfigsSectionProps) {
  return (
<section ref={sectionRef} className="space-y-3 scroll-mt-4">
  <div className="flex items-center justify-between gap-2.5">
    <div className="flex items-center gap-2.5">
      <h2 className="text-sm font-semibold tracking-tight">
        Saved Configs{" "}
        <span className="text-xs font-mono text-[var(--ch-muted)]">
          {hasActiveFilters
            ? `${filteredAndSortedConfigs.length} of ${configs.length}`
            : configs.length}
        </span>
      </h2>
      {hasActiveFilters && (
        <button
          type="button"
          onClick={onResetFilters}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[4px] text-[11px] ch-btn cursor-pointer"
          title="Reset all filters and search"
        >
          <RotateCcw className="w-3 h-3" />
          Clear
        </button>
      )}
    </div>
  </div>

  {/* Single Horizontal Control Strip: Sort (leftmost) + Filters + Search */}
  <div className="ch-surface rounded-xl px-2.5 py-2 flex flex-wrap items-center gap-2">
    {/* Leftmost: Sort + Direction */}
    <div className="flex items-center gap-1 shrink-0">
      <select
        aria-label="Sort saved configs"
        value={sortKey}
        onChange={(e) => onUpdateSortKey(e.target.value as SortKey)}
        className="rounded-lg border px-2.5 py-1.5 text-xs ch-btn cursor-pointer"
      >
        <option value="default">Sort: Default</option>
        <option value="speed">Sort: Speed (tok/s)</option>
        <option value="context">Sort: Context (n_ctx)</option>
        <option value="reasoning">Sort: Reasoning</option>
        <option value="size">Sort: Model Size</option>
        <option value="name">Sort: Name</option>
      </select>
      {sortKey !== "default" && (
        <button
          type="button"
          onClick={onToggleSortDir}
          className="p-1.5 rounded-lg ch-btn cursor-pointer"
          title={
            sortDir === "desc"
              ? "Descending (click for ascending)"
              : "Ascending (click for descending)"
          }
          aria-label="Toggle sort direction"
        >
          {sortDir === "desc" ? (
            <ArrowDownWideNarrow className="w-3.5 h-3.5" />
          ) : (
            <ArrowUpNarrowWide className="w-3.5 h-3.5" />
          )}
        </button>
      )}
    </div>

    <div
      className="hidden sm:block h-5 w-px"
      style={{ backgroundColor: "var(--ch-border)" }}
    />

    {/* Filters: Family, Engine, GPUs, Status */}
    {availableFamilies.length > 0 && (
      <select
        aria-label="Filter by model family"
        value={familyFilter}
        onChange={(e) => onFamilyFilterChange(e.target.value)}
        className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer max-w-44"
      >
        <option value="all">All families</option>
        {availableFamilies.map(([fid, fname]) => (
          <option key={fid} value={fid}>
            {fname}
          </option>
        ))}
      </select>
    )}

    {availableEngines.length > 0 && (
      <select
        aria-label="Filter by engine"
        value={engineFilter}
        onChange={(e) => onEngineFilterChange(e.target.value)}
        className="rounded-lg border px-2 py-1.5 text-xs ch-btn font-mono cursor-pointer max-w-44"
      >
        <option value="all">All engines</option>
        {availableEngines.map((eng) => (
          <option key={eng} value={eng}>
            {eng}
          </option>
        ))}
      </select>
    )}

    <select
      aria-label="Filter by GPU placement"
      value={gpuFilter}
      onChange={(e) => onGpuFilterChange(e.target.value as GpuFilter)}
      className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer"
    >
      <option value="all">All GPUs</option>
      <option value="single">Single GPU</option>
      <option value="multi">Multi-GPU</option>
    </select>

    <select
      aria-label="Filter by status"
      value={statusFilter}
      onChange={(e) => onStatusFilterChange(e.target.value as StatusFilter)}
      className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer"
    >
      <option value="all">All status</option>
      <option value="running">Running</option>
      <option value="benchmarked">Benchmarked</option>
      <option value="unbenched">Unbenched</option>
    </select>

    {/* Search on the same horizontal strip */}
    <label className="flex items-center gap-1.5 rounded-lg border px-2.5 ch-btn flex-1 min-w-[160px] sm:ml-auto sm:max-w-xs">
      <Search className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0" />
      <input
        value={search}
        onChange={(e) => onSearchChange(e.target.value)}
        placeholder="Search Configs…"
        className="bg-transparent outline-none text-xs py-1.5 w-full"
      />
    </label>
  </div>

  {/* Tag Filter Chips Row */}
  <div className="flex flex-wrap gap-1.5">
      {(
        [
          ["all", "All"],
          ["starred", "Starred"],
        ] as [string, string][]
      ).map(([id, label]) => {
        const active = tagFilter === id;
        return (
          <button
            key={id}
            type="button"
            onClick={() => onTagFilterChange(id)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-[4px] text-xs font-medium border transition cursor-pointer ${
              active
                ? "ch-card text-[var(--ch-fg)]"
                : "border-transparent text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
            }`}
            style={
              active
                ? {
                    borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))",
                  }
                : undefined
            }
          >
            {id === "starred" && (
              <Star
                className="w-3 h-3"
                style={active ? { color: "var(--ch-accent)" } : undefined}
              />
            )}
            {label}
          </button>
        );
      })}
      {roleTags.map((id) => {
        const matched = findRoleByTag(apiRoles, id);
        const matchedCol = matched ? resolveRoleColor(matched.color) : null;
        const active = tagFilter.toLowerCase() === id.toLowerCase();
        return (
          <button
            key={id}
            type="button"
            onClick={() => onTagFilterChange(active ? "all" : id)}
            className="inline-flex items-center px-2.5 py-1 rounded-[4px] text-xs font-medium border transition cursor-pointer"
            style={
              active && matchedCol
                ? {
                    borderColor: `color-mix(in srgb, ${matchedCol} 65%, transparent)`,
                    backgroundColor: `color-mix(in srgb, ${matchedCol} 16%, var(--ch-card))`,
                    color: matchedCol,
                  }
                : matchedCol
                  ? {
                      borderColor: `color-mix(in srgb, ${matchedCol} 34%, transparent)`,
                      color: "var(--ch-muted)",
                    }
                  : undefined
            }
            title={matched ? `Filter Configs tagged ${id} (${matched.label} role)` : undefined}
          >
            {matched?.label ?? id}
          </button>
        );
      })}
      {customTags.map((id) => {
        const active = tagFilter.toLowerCase() === id.toLowerCase();
        return (
          <button
            key={id}
            type="button"
            onClick={() => onTagFilterChange(active ? "all" : id)}
            className={`inline-flex items-center px-2.5 py-1 rounded-[4px] text-xs font-medium font-mono border transition cursor-pointer ${
              active
                ? "ch-card text-[var(--ch-fg)]"
                : "border ch-divider text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
            }`}
            style={
              active
                ? {
                    borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))",
                  }
                : undefined
            }
          >
            {id}
          </button>
        );
      })}
  </div>

  {filteredAndSortedConfigs.length === 0 ? (
    <div className="ch-card rounded-xl p-8 text-center space-y-2 text-xs text-[var(--ch-muted)]">
      <div>No Configs match the current filters.</div>
      {hasActiveFilters && (
        <button
          type="button"
          onClick={onResetFilters}
          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn cursor-pointer"
        >
          <RotateCcw className="w-3 h-3" /> Clear Filters
        </button>
      )}
    </div>
  ) : (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
      {filteredAndSortedConfigs.map((c) => renderCard(c))}
    </div>
  )}
</section>
  );
}
