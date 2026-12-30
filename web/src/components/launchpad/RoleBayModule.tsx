import type { MutableRefObject } from "react";
import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  Filter,
  GripVertical,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Star,
  Trash2,
  Unlink,
  X,
} from "lucide-react";
import type { ApiRole, ModelArtifact, RunConfig } from "../../types/chassis";
import { fmtCtx, resolveRoleColor } from "../../utils/format";
import { DashedBorder } from "../DashedBorder";
import {
  DEFAULT_BENCH_FILTER,
  EMPTY_BENCH_SLOTS,
  REASONING_RANK,
} from "./types";
import type {
  BenchViewFilter,
  DragPayload,
  GpuFilter,
  SortKey,
  StatusFilter,
} from "./types";

export interface RoleHelper {
  artifact?: ModelArtifact;
  isLoaded: boolean;
  isLoading: boolean;
  measuredDecodeTps: number | null;
}

export interface RoleBayModuleProps {
  role: ApiRole;
  apiRoles: ApiRole[];
  configs: RunConfig[];
  artifacts: ModelArtifact[];
  busy: string | null;
  drag: DragPayload | null;
  roleDropOver: { id: string; pos: "before" | "after" } | null;
  slotDropRoleId: string | null;
  benchDropRoleId: string | null;
  benchRowDrop: { roleId: string; configId: string; pos: "before" | "after" } | null;
  confirmDelete: string | null;
  openBenchFilterRoleId: string | null;
  benchFilter: BenchViewFilter;
  benchOrderByRole: string[];
  availableFamilies: [string, string][];
  availableEngines: string[];
  familyByArtifact: Map<string, import("../../types/chassis").ModelFamily>;
  helperFor: (config: RunConfig) => RoleHelper;
  renderCard: (config: RunConfig, roleOverride?: ApiRole) => React.ReactNode;
  roleArticleRefs: MutableRefObject<Record<string, HTMLElement | null>>;
  onDragChange: (next: DragPayload | null) => void;
  onRoleDropOverChange: (
    next:
      | { id: string; pos: "before" | "after" }
      | null
      | ((cur: { id: string; pos: "before" | "after" } | null) => { id: string; pos: "before" | "after" } | null),
  ) => void;
  onSlotDropRoleIdChange: (next: string | null | ((cur: string | null) => string | null)) => void;
  onBenchDropRoleIdChange: (next: string | null | ((cur: string | null) => string | null)) => void;
  onBenchRowDropChange: (
    next:
      | { roleId: string; configId: string; pos: "before" | "after" }
      | null
      | ((cur: { roleId: string; configId: string; pos: "before" | "after" } | null) => { roleId: string; configId: string; pos: "before" | "after" } | null),
  ) => void;
  onConfirmDeleteChange: (next: string | null) => void;
  onOpenBenchFilterRoleIdChange: (next: string | null | ((cur: string | null) => string | null)) => void;
  onClearAllDrag: () => void;
  onDropRole: (targetRoleId: string, pos: "before" | "after") => void;
  onDropBenchReorder: (
    roleId: string,
    currentList: RunConfig[],
    targetConfigId: string,
    pos: "before" | "after",
  ) => void;
  onPin: (roleId: string, configId: string) => Promise<void>;
  onUnpin: (roleId: string) => Promise<void>;
  onToggleTag: (config: RunConfig, roleId: string, add: boolean) => Promise<void>;
  onPatchBenchFilter: (roleId: string, patch: Partial<BenchViewFilter>) => void;
  onOpenPicker: (role: ApiRole, mode: "pin" | "bench") => void;
  onEditRole: (role: ApiRole) => void;
  onDeleteRole?: (roleId: string) => Promise<void>;
  onInspectConfig: (configId: string) => void;
}

export function RoleBayModule({
  role,
  apiRoles,
  configs,
  artifacts,
  busy,
  drag,
  roleDropOver,
  slotDropRoleId,
  benchDropRoleId,
  benchRowDrop,
  confirmDelete,
  openBenchFilterRoleId,
  benchFilter,
  benchOrderByRole,
  availableFamilies,
  availableEngines,
  familyByArtifact,
  helperFor,
  renderCard,
  roleArticleRefs,
  onDragChange,
  onRoleDropOverChange,
  onSlotDropRoleIdChange,
  onBenchDropRoleIdChange,
  onBenchRowDropChange,
  onConfirmDeleteChange,
  onOpenBenchFilterRoleIdChange,
  onClearAllDrag,
  onDropRole,
  onDropBenchReorder,
  onPin,
  onUnpin,
  onToggleTag,
  onPatchBenchFilter,
  onOpenPicker,
  onEditRole,
  onDeleteRole,
  onInspectConfig,
}: RoleBayModuleProps) {
const roleCol = resolveRoleColor(role.color);
const bound = role.config_id
  ? configs.find((c) => c.config_id === role.config_id)
  : undefined;
const roleIdLower = role.id.toLowerCase();
const bf = benchFilter;
const q = bf.search.trim().toLowerCase();
const activeBenchFilterCount =
  (bf.family !== "all" ? 1 : 0) +
  (bf.engine !== "all" ? 1 : 0) +
  (bf.gpu !== "all" ? 1 : 0) +
  (bf.status !== "all" ? 1 : 0);
const hasBenchFilterOrSearch = activeBenchFilterCount > 0 || q.length > 0;
const customOrder = benchOrderByRole;
const orderRank = new Map(customOrder.map((cid, idx) => [cid, idx]));

// Only show configs explicitly tagged with this role (sorted by persisted bench order first)
const allTaggedForRole = configs
  .filter(
    (c) =>
      c.enabled &&
      c.config_id !== role.config_id &&
      (c.tags ?? []).some((t) => t.toLowerCase() === roleIdLower),
  )
  .sort((a, b) => {
    const ra = orderRank.get(a.config_id);
    const rb = orderRank.get(b.config_id);
    if (ra !== undefined && rb !== undefined) return ra - rb;
    if (ra !== undefined) return -1;
    if (rb !== undefined) return 1;
    if (a.starred !== b.starred) return a.starred ? -1 : 1;
    return (a.display_name || a.config_id).localeCompare(
      b.display_name || b.config_id,
    );
  });

const canDragBenchRows = !hasBenchFilterOrSearch && bf.sortKey === "default";

const visibleBench = (() => {
  const filtered = allTaggedForRole.filter((c) => {
    if (bf.family !== "all") {
      const fam = familyByArtifact.get(c.artifact_id);
      if (!fam || fam.family_id !== bf.family) return false;
    }
    if (bf.engine !== "all" && c.engine_component !== bf.engine) return false;
    const gCount = Math.max(1, c.placement.gpus.length);
    if (bf.gpu === "single" && gCount !== 1) return false;
    if (bf.gpu === "multi" && gCount < 2) return false;
    if (bf.status !== "all") {
      const h = helperFor(c);
      if (bf.status === "running" && !h.isLoaded && !h.isLoading) return false;
      if (bf.status === "benchmarked" && h.measuredDecodeTps == null) return false;
      if (bf.status === "unbenched" && h.measuredDecodeTps != null) return false;
    }
    if (q) {
      const fam = familyByArtifact.get(c.artifact_id);
      const hay =
        `${c.display_name ?? ""} ${c.config_id} ${fam?.name ?? ""} ${c.engine_component} ${(c.tags ?? []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (bf.sortKey === "default") return filtered;
  const dir = bf.sortDir === "asc" ? 1 : -1;
  return [...filtered].sort((a, b) => {
    if (bf.sortKey === "name") {
      return (
        dir *
        (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id)
      );
    }
    if (bf.sortKey === "speed") {
      const ha = helperFor(a).measuredDecodeTps;
      const hb = helperFor(b).measuredDecodeTps;
      if (ha == null && hb == null) return 0;
      if (ha == null) return 1;
      if (hb == null) return -1;
      return dir * (ha - hb);
    }
    if (bf.sortKey === "context") {
      return dir * (a.runtime.n_ctx - b.runtime.n_ctx);
    }
    if (bf.sortKey === "reasoning") {
      const ra = REASONING_RANK[(a.reasoning_mode || "off").toLowerCase()] ?? 0;
      const rb = REASONING_RANK[(b.reasoning_mode || "off").toLowerCase()] ?? 0;
      if (ra !== rb) return dir * (ra - rb);
      return (a.display_name || a.config_id).localeCompare(
        b.display_name || b.config_id,
      );
    }
    if (bf.sortKey === "size") {
      const sa = artifacts.find((x) => x.artifact_id === a.artifact_id)?.size_bytes ?? 0;
      const sb = artifacts.find((x) => x.artifact_id === b.artifact_id)?.size_bytes ?? 0;
      return dir * (sa - sb);
    }
    return 0;
  });
})();

const isDraggingRole = drag?.kind === "role" && drag.roleId === role.id;
const dropBefore =
  drag?.kind === "role" &&
  roleDropOver?.id === role.id &&
  roleDropOver.pos === "before" &&
  drag.roleId !== role.id;
const dropAfter =
  drag?.kind === "role" &&
  roleDropOver?.id === role.id &&
  roleDropOver.pos === "after" &&
  drag.roleId !== role.id;

const canDropOnSlot =
  (drag?.kind === "config" && drag.configId !== role.config_id) ||
  (drag?.kind === "bench" && drag.configId !== role.config_id);
const isSlotDropActive = slotDropRoleId === role.id && canDropOnSlot;

const canDropOnBench =
  drag?.kind === "config" && drag.configId !== role.config_id;
const isBenchDropActive = benchDropRoleId === role.id && canDropOnBench;
  return (
<div className="relative">
  {dropBefore && (
    <div
      className="absolute -top-2.5 inset-x-0 h-1 rounded-full z-10 pointer-events-none"
      style={{ backgroundColor: "var(--ch-accent)" }}
    />
  )}
  <article
    ref={(el) => {
      roleArticleRefs.current[role.id] = el;
    }}
    onDragOver={(e) => {
      if (!drag || drag.kind !== "role" || drag.roleId === role.id) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
      const rect = e.currentTarget.getBoundingClientRect();
      const pos: "before" | "after" =
        e.clientY < rect.top + rect.height / 2 ? "before" : "after";
      onRoleDropOverChange((cur) =>
        cur?.id === role.id && cur.pos === pos ? cur : { id: role.id, pos },
      );
    }}
    onDragLeave={(e) => {
      if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
        onRoleDropOverChange((cur) => (cur?.id === role.id ? null : cur));
      }
    }}
    onDrop={(e) => {
      if (!drag || drag.kind !== "role") return;
      e.preventDefault();
      const pos = roleDropOver?.id === role.id ? roleDropOver.pos : "after";
      onDropRole(role.id, pos);
      onClearAllDrag();
    }}
    className={`ch-card rounded-xl transition-opacity ${
      isDraggingRole ? "opacity-50" : ""
    }`}
    style={{ borderTop: `5px solid ${roleCol}` }}
  >
    {/* Unified Aligned Top Bar: Draggable to reorder API Roles */}
    <div
      draggable={apiRoles.length > 1}
      onDragStart={(e) => {
        const target = e.target as HTMLElement | null;
        if (target?.closest("button, input, select, a, [data-no-drag]")) {
          e.preventDefault();
          return;
        }
        onDragChange({ kind: "role", roleId: role.id });
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", role.id);
        const articleEl = roleArticleRefs.current[role.id];
        if (articleEl) {
          e.dataTransfer.setDragImage(articleEl, 24, 20);
        }
      }}
      onDragEnd={onClearAllDrag}
      title={
        apiRoles.length > 1 ? "Drag header bar to reorder API Roles" : undefined
      }
      className={`grid grid-cols-1 lg:grid-cols-[minmax(360px,460px)_1fr] border-b ch-divider select-none ${
        apiRoles.length > 1 ? "cursor-grab active:cursor-grabbing" : ""
      }`}
    >
      {/* Left Header Cell */}
      <div
        className="min-h-11 py-1.5 px-4 rounded-t-[7px] lg:rounded-tr-none flex items-center justify-between gap-2 min-w-0"
        style={{
          backgroundColor: `color-mix(in srgb, ${roleCol} 8%, transparent)`,
        }}
      >
        <div className="flex items-center gap-2 min-w-0">
          {apiRoles.length > 1 && (
            <GripVertical className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0 opacity-70" />
          )}
          <div className="flex items-baseline gap-2 min-w-0">
            <h3 className="text-sm font-semibold tracking-tight shrink-0">
              {role.label}
            </h3>
            {role.desc && (
              <span
                className="text-xs text-[var(--ch-muted)] truncate"
                title={role.desc}
              >
                {role.desc}
              </span>
            )}
          </div>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {bound && (
            <button
              type="button"
              disabled={busy === `unpin:${role.id}`}
              onClick={() => void onUnpin(role.id)}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] ch-btn-ghost cursor-pointer"
              title={`Unpin ${bound.display_name || bound.config_id} from ${role.label}`}
            >
              <Unlink className="w-3 h-3" />
              <span>Unpin</span>
            </button>
          )}
          <button
            type="button"
            aria-label={`Edit ${role.label}`}
            onClick={() => onEditRole(role)}
            className="p-1.5 rounded-lg ch-btn-ghost cursor-pointer"
            title={`Edit ${role.label}`}
          >
            <Pencil className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            aria-label={`Delete ${role.label}`}
            onClick={() => onConfirmDeleteChange(role.id)}
            className="p-1.5 rounded-lg ch-btn-ghost text-[var(--ch-err)] cursor-pointer"
            title={`Delete ${role.label}`}
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Right Header Cell — aligned header bar that wraps cleanly at narrower widths */}
      <div
        className="min-h-11 py-1.5 px-3.5 lg:rounded-tr-[7px] border-t lg:border-t-0 lg:border-l ch-divider flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 min-w-0"
        style={{
          backgroundColor:
            "color-mix(in srgb, var(--ch-surface) 65%, var(--ch-card))",
        }}
      >
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-xs font-semibold tracking-tight">Swap Bench</span>
          <span className="text-[11px] font-mono text-[var(--ch-muted)]">
            {hasBenchFilterOrSearch
              ? `${visibleBench.length}/${allTaggedForRole.length}`
              : allTaggedForRole.length}
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-1.5 min-w-0" data-no-drag>
          {/* Compact Sort */}
          <div className="flex items-center gap-0.5 shrink-0">
            <select
              aria-label={`Sort ${role.label} swap bench`}
              value={bf.sortKey}
              onChange={(e) => {
                const nextKey = e.target.value as SortKey;
                onPatchBenchFilter(role.id, {
                  sortKey: nextKey,
                  sortDir: nextKey === "name" ? "asc" : "desc",
                });
              }}
              className="rounded-md border px-1.5 py-1 text-[11px] ch-btn cursor-pointer"
            >
              <option value="default">Sort: Custom</option>
              <option value="speed">Speed</option>
              <option value="context">Context</option>
              <option value="reasoning">Reasoning</option>
              <option value="size">Size</option>
              <option value="name">Name</option>
            </select>
            {bf.sortKey !== "default" && (
              <button
                type="button"
                onClick={() =>
                  onPatchBenchFilter(role.id, {
                    sortDir: bf.sortDir === "desc" ? "asc" : "desc",
                  })
                }
                className="p-1 rounded-md ch-btn cursor-pointer"
                title={bf.sortDir === "desc" ? "Descending" : "Ascending"}
                aria-label={`Toggle ${role.label} swap bench sort direction`}
              >
                {bf.sortDir === "desc" ? (
                  <ArrowDownWideNarrow className="w-3 h-3" />
                ) : (
                  <ArrowUpNarrowWide className="w-3 h-3" />
                )}
              </button>
            )}
          </div>

          {/* Compact Filters Popover */}
          <div className="relative shrink-0">
            <button
              type="button"
              onClick={() =>
                onOpenBenchFilterRoleIdChange((cur) =>
                  cur === role.id ? null : role.id,
                )
              }
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] ch-btn cursor-pointer"
              style={
                activeBenchFilterCount > 0
                  ? {
                      borderColor:
                        "color-mix(in srgb, var(--ch-accent) 60%, var(--ch-border))",
                      color: "var(--ch-accent)",
                    }
                  : undefined
              }
              title={`Filter ${role.label} swap bench`}
            >
              <Filter className="w-3 h-3" />
              <span className="hidden sm:inline">Filters</span>
              {activeBenchFilterCount > 0 && (
                <span className="font-mono text-[10px] font-semibold">
                  ({activeBenchFilterCount})
                </span>
              )}
            </button>

            {openBenchFilterRoleId === role.id && (
              <div
                className="absolute right-0 top-full mt-1.5 z-40 w-60 rounded-xl border ch-divider p-3 shadow-2xl space-y-2.5 text-xs"
                style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[11px]">
                    Filter Swap Bench
                  </span>
                  <div className="flex items-center gap-1">
                    {activeBenchFilterCount > 0 && (
                      <button
                        type="button"
                        onClick={() =>
                          onPatchBenchFilter(role.id, {
                            family: "all",
                            engine: "all",
                            gpu: "all",
                            status: "all",
                          })
                        }
                        className="text-[10px] underline text-[var(--ch-muted)] hover:text-[var(--ch-fg)] cursor-pointer"
                      >
                        Reset
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onOpenBenchFilterRoleIdChange(null)}
                      className="p-0.5 rounded ch-btn-ghost cursor-pointer"
                      aria-label="Close swap bench filters"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                <label className="block space-y-1">
                  <span className="text-[10px] text-[var(--ch-muted)]">
                    Model Family
                  </span>
                  <select
                    value={bf.family}
                    onChange={(e) =>
                      onPatchBenchFilter(role.id, { family: e.target.value })
                    }
                    className="w-full rounded-md border px-2 py-1 text-xs ch-btn cursor-pointer"
                  >
                    <option value="all">All families</option>
                    {availableFamilies.map(([fid, fname]) => (
                      <option key={fid} value={fid}>
                        {fname}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="text-[10px] text-[var(--ch-muted)]">Engine</span>
                  <select
                    value={bf.engine}
                    onChange={(e) =>
                      onPatchBenchFilter(role.id, { engine: e.target.value })
                    }
                    className="w-full rounded-md border px-2 py-1 text-xs ch-btn font-mono cursor-pointer"
                  >
                    <option value="all">All engines</option>
                    {availableEngines.map((eng) => (
                      <option key={eng} value={eng}>
                        {eng}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[10px] text-[var(--ch-muted)]">GPUs</span>
                    <select
                      value={bf.gpu}
                      onChange={(e) =>
                        onPatchBenchFilter(role.id, {
                          gpu: e.target.value as GpuFilter,
                        })
                      }
                      className="w-full rounded-md border px-1.5 py-1 text-xs ch-btn cursor-pointer"
                    >
                      <option value="all">All</option>
                      <option value="single">Single</option>
                      <option value="multi">Multi</option>
                    </select>
                  </label>

                  <label className="block space-y-1">
                    <span className="text-[10px] text-[var(--ch-muted)]">
                      Status
                    </span>
                    <select
                      value={bf.status}
                      onChange={(e) =>
                        onPatchBenchFilter(role.id, {
                          status: e.target.value as StatusFilter,
                        })
                      }
                      className="w-full rounded-md border px-1.5 py-1 text-xs ch-btn cursor-pointer"
                    >
                      <option value="all">All</option>
                      <option value="running">Running</option>
                      <option value="benchmarked">Benched</option>
                      <option value="unbenched">Unbenched</option>
                    </select>
                  </label>
                </div>
              </div>
            )}
          </div>

          {/* Compact Search */}
          <label className="hidden sm:flex items-center gap-1 w-24 sm:w-28 2xl:w-36 rounded-md border px-2 ch-btn min-w-0">
            <Search className="w-3 h-3 text-[var(--ch-muted)] shrink-0" />
            <input
              value={bf.search}
              onChange={(e) =>
                onPatchBenchFilter(role.id, { search: e.target.value })
              }
              placeholder="Search…"
              className="bg-transparent outline-none text-[11px] w-full py-1"
            />
          </label>

          <button
            type="button"
            onClick={() => onOpenPicker(role, "bench")}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] ch-btn shrink-0 cursor-pointer"
            title={`Add a config to ${role.label} swap bench`}
          >
            <Plus className="w-3 h-3" />
            <span>Add</span>
          </button>
        </div>
      </div>
    </div>

    {/* Body Grid: Left Solid Role-Colored Slot Well | Right Connected Swap Bench */}
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(360px,460px)_1fr]">
      {/* Left Side: Solid Role-Colored Bay Backdrop + Drop Zone for ConfigCard / Bench Row */}
      <div
        className="relative p-4 lg:rounded-bl-[11px] flex flex-col justify-center gap-3 min-w-0 h-[304px] transition"
        style={{
          backgroundColor: roleCol,
          outline: isSlotDropActive ? "2px solid var(--ch-fg)" : undefined,
          outlineOffset: isSlotDropActive ? "-3px" : undefined,
        }}
        onDragOver={(e) => {
          if (!canDropOnSlot) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "move";
          onSlotDropRoleIdChange(role.id);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            onSlotDropRoleIdChange((cur) => (cur === role.id ? null : cur));
          }
        }}
        onDrop={(e) => {
          if (!canDropOnSlot || !drag) return;
          if (drag.kind !== "config" && drag.kind !== "bench") return;
          e.preventDefault();
          e.stopPropagation();
          void onPin(role.id, drag.configId);
          onClearAllDrag();
        }}
      >
        {isSlotDropActive && (
          <div
            className="pointer-events-none absolute inset-2 z-20 rounded-xl border-2 border-dashed flex items-center justify-center text-xs font-semibold shadow-lg"
            style={{
              backgroundColor: "color-mix(in srgb, var(--ch-bg) 82%, transparent)",
              borderColor: "var(--ch-fg)",
              color: "var(--ch-fg)",
            }}
          >
            Drop to pin to {role.label}
          </div>
        )}

        {confirmDelete === role.id && (
          <div
            className="absolute inset-x-4 top-4 z-20 flex items-center justify-between gap-2 rounded-lg border ch-divider px-3 py-2 text-xs shadow-lg"
            style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
          >
            <span>
              Delete role <code>{role.id}</code>?
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                className="ch-btn-primary px-2.5 py-1 rounded-lg font-medium cursor-pointer"
                onClick={() => {
                  void onDeleteRole?.(role.id);
                  onConfirmDeleteChange(null);
                }}
              >
                Delete
              </button>
              <button
                type="button"
                className="ch-btn px-2.5 py-1 rounded-lg cursor-pointer"
                onClick={() => onConfirmDeleteChange(null)}
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {bound ? (
          <div className="rounded-xl shadow-md">{renderCard(bound, role)}</div>
        ) : (
          <button
            type="button"
            onClick={() => onOpenPicker(role, "pin")}
            className="h-[272px] w-full rounded-xl ch-empty-slot p-4 flex flex-col items-center justify-center text-center gap-2 transition cursor-pointer group shadow-inner hover:brightness-105"
            style={{
              backgroundColor: "color-mix(in srgb, var(--ch-bg) 86%, transparent)",
              color: "var(--ch-fg)",
            }}
          >
            <DashedBorder radius={12} />
            <span
              className="w-9 h-9 rounded-full flex items-center justify-center border transition-transform group-hover:scale-105"
              style={{
                backgroundColor: "var(--ch-card)",
                borderColor: "var(--ch-border)",
              }}
            >
              <Plus className="w-4 h-4 text-[var(--ch-fg)]" />
            </span>
            <div className="text-xs font-semibold">Empty {role.label} Slot</div>
            <p className="text-[11px] text-[var(--ch-muted)] max-w-xs">
              Click to choose a Config or drag one here to pin for{" "}
              <code>{role.id}</code>
            </p>
          </button>
        )}
      </div>

      {/* Right Side: Connected 5-Slot Swap Bench + Drop Zone for ConfigCard */}
      <div
        className="relative border-t lg:border-t-0 lg:border-l ch-divider rounded-b-[11px] lg:rounded-bl-none lg:rounded-br-[11px] overflow-hidden flex flex-col min-w-0 h-[304px] transition"
        style={{
          backgroundColor:
            "color-mix(in srgb, var(--ch-surface) 55%, var(--ch-card))",
          outline: isBenchDropActive ? "2px dashed var(--ch-accent)" : undefined,
          outlineOffset: isBenchDropActive ? "-3px" : undefined,
        }}
        onDragOver={(e) => {
          if (!canDropOnBench) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
          onBenchDropRoleIdChange(role.id);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            onBenchDropRoleIdChange((cur) => (cur === role.id ? null : cur));
          }
        }}
        onDrop={(e) => {
          if (!canDropOnBench || !drag || drag.kind !== "config") return;
          e.preventDefault();
          e.stopPropagation();
          const targetCfg = configs.find((c) => c.config_id === drag.configId);
          if (targetCfg) {
            void onToggleTag(targetCfg, role.id, true);
          }
          onClearAllDrag();
        }}
      >
        {isBenchDropActive && (
          <div
            className="pointer-events-none absolute inset-2 z-20 rounded-xl border-2 border-dashed flex items-center justify-center text-xs font-semibold"
            style={{
              backgroundColor: "color-mix(in srgb, var(--ch-bg) 82%, transparent)",
              borderColor: "var(--ch-accent)",
              color: "var(--ch-accent)",
            }}
          >
            Drop to add to {role.label} Swap Bench
          </div>
        )}

        {visibleBench.length === 0 && hasBenchFilterOrSearch ? (
          <div className="flex-1 flex flex-col items-center justify-center gap-2 px-4 py-8 text-center text-xs text-[var(--ch-muted)]">
            <div>No tagged Configs match the current filters.</div>
            <button
              type="button"
              onClick={() => onPatchBenchFilter(role.id, DEFAULT_BENCH_FILTER)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md ch-btn text-[11px] cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" /> Reset filters
            </button>
          </div>
        ) : (
          /* Spaced 5-Slot Rack: individual rounded slot cards (populated + remaining empty up to 5) */
          <div className="p-4 flex flex-col gap-2 h-[304px] overflow-y-auto">
            {visibleBench.map((c) => {
              const candArtifact = artifacts.find(
                (a) => a.artifact_id === c.artifact_id,
              );
              const gpuCount = Math.max(1, c.placement.gpus.length);
              const isSwapping = busy === `${role.id}:${c.config_id}`;
              const isRemoving = busy === `tag:${role.id}:${c.config_id}`;
              const isDraggingRow =
                drag?.kind === "bench" &&
                drag.roleId === role.id &&
                drag.configId === c.config_id;
              const rowDropBefore =
                drag?.kind === "bench" &&
                drag.roleId === role.id &&
                drag.configId !== c.config_id &&
                benchRowDrop?.roleId === role.id &&
                benchRowDrop.configId === c.config_id &&
                benchRowDrop.pos === "before";
              const rowDropAfter =
                drag?.kind === "bench" &&
                drag.roleId === role.id &&
                drag.configId !== c.config_id &&
                benchRowDrop?.roleId === role.id &&
                benchRowDrop.configId === c.config_id &&
                benchRowDrop.pos === "after";

              return (
                <div
                  key={c.config_id}
                  draggable={canDragBenchRows}
                  onDragStart={(e) => {
                    const target = e.target as HTMLElement | null;
                    if (target?.closest("button, input, select, a")) {
                      e.preventDefault();
                      return;
                    }
                    e.stopPropagation();
                    onDragChange({
                      kind: "bench",
                      roleId: role.id,
                      configId: c.config_id,
                    });
                    e.dataTransfer.effectAllowed = "move";
                    e.dataTransfer.setData("text/plain", c.config_id);
                  }}
                  onDragEnd={onClearAllDrag}
                  onDragOver={(e) => {
                    if (
                      !drag ||
                      drag.kind !== "bench" ||
                      drag.roleId !== role.id ||
                      drag.configId === c.config_id
                    ) {
                      return;
                    }
                    e.preventDefault();
                    e.stopPropagation();
                    e.dataTransfer.dropEffect = "move";
                    const rect = e.currentTarget.getBoundingClientRect();
                    const pos: "before" | "after" =
                      e.clientY < rect.top + rect.height / 2 ? "before" : "after";
                    onBenchRowDropChange((cur) =>
                      cur?.roleId === role.id &&
                      cur.configId === c.config_id &&
                      cur.pos === pos
                        ? cur
                        : { roleId: role.id, configId: c.config_id, pos },
                    );
                  }}
                  onDragLeave={(e) => {
                    if (
                      !e.currentTarget.contains(e.relatedTarget as Node | null)
                    ) {
                      onBenchRowDropChange((cur) =>
                        cur?.roleId === role.id && cur.configId === c.config_id
                          ? null
                          : cur,
                      );
                    }
                  }}
                  onDrop={(e) => {
                    if (
                      !drag ||
                      drag.kind !== "bench" ||
                      drag.roleId !== role.id
                    ) {
                      return;
                    }
                    e.preventDefault();
                    e.stopPropagation();
                    const pos =
                      benchRowDrop?.roleId === role.id &&
                      benchRowDrop.configId === c.config_id
                        ? benchRowDrop.pos
                        : "after";
                    onDropBenchReorder(
                      role.id,
                      allTaggedForRole,
                      c.config_id,
                      pos,
                    );
                    onClearAllDrag();
                  }}
                  className={`relative h-[48px] shrink-0 rounded-lg border ch-card px-3 py-1.5 flex items-center justify-between gap-2.5 text-xs hover:brightness-105 transition select-none ${
                    canDragBenchRows ? "cursor-grab active:cursor-grabbing" : ""
                  } ${isDraggingRow ? "opacity-45" : ""}`}
                  style={{ borderColor: roleCol }}
                >
                  {rowDropBefore && (
                    <div
                      className="absolute -top-1.5 inset-x-1 h-0.5 rounded-full pointer-events-none"
                      style={{ backgroundColor: "var(--ch-accent)" }}
                    />
                  )}
                  {rowDropAfter && (
                    <div
                      className="absolute -bottom-1.5 inset-x-1 h-0.5 rounded-full pointer-events-none"
                      style={{ backgroundColor: "var(--ch-accent)" }}
                    />
                  )}

                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    {canDragBenchRows && (
                      <GripVertical className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0 opacity-60" />
                    )}
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {c.starred && (
                          <Star
                            className="w-3 h-3 shrink-0"
                            style={{ color: "var(--ch-accent)" }}
                            fill="currentColor"
                          />
                        )}
                        <button
                          type="button"
                          onClick={() => onInspectConfig(c.config_id)}
                          className="font-medium truncate text-left hover:underline cursor-pointer"
                          title="Open Config settings"
                        >
                          {c.display_name || c.config_id}
                        </button>
                      </div>
                      <div className="flex items-center gap-1.5 flex-nowrap overflow-hidden whitespace-nowrap text-[11px] text-[var(--ch-muted)] font-mono tnum">
                        {candArtifact?.quant && (
                          <span className="shrink-0">{candArtifact.quant} ·</span>
                        )}
                        <span className="truncate">{c.engine_component}</span>
                        <span>· {fmtCtx(c.runtime.n_ctx)}</span>
                        <span>
                          · {gpuCount} GPU{gpuCount > 1 ? "s" : ""}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      disabled={isSwapping}
                      onClick={() => void onPin(role.id, c.config_id)}
                      className="px-2.5 py-1 rounded-md ch-btn font-medium text-xs cursor-pointer min-w-[74px] text-center"
                    >
                      {isSwapping ? "Swapping…" : bound ? "Swap In" : "Pin"}
                    </button>
                    <button
                      type="button"
                      disabled={isRemoving}
                      onClick={() => void onToggleTag(c, role.id, false)}
                      className="p-1 rounded-md ch-btn-ghost cursor-pointer"
                      title={`Remove ${role.id} tag from this Config`}
                      aria-label={`Remove ${c.display_name || c.config_id} from ${role.label} bench`}
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}

            {/* Pad remaining slots up to 5 spaced rounded slots with role-color highlight */}
            {!hasBenchFilterOrSearch &&
              Array.from({
                length: Math.max(0, EMPTY_BENCH_SLOTS - visibleBench.length),
              }).map((_, idx) => (
                <button
                  key={`empty-bench-${idx}`}
                  type="button"
                  onClick={() => onOpenPicker(role, "bench")}
                  className="h-[48px] shrink-0 w-full rounded-lg ch-empty-slot px-4 flex items-center justify-center gap-2 text-xs text-[var(--ch-muted)] hover:text-[var(--ch-fg)] hover:brightness-110 transition cursor-pointer"
                  style={{
                    backgroundColor: `color-mix(in srgb, ${roleCol} 14%, var(--ch-bg))`,
                  }}
                >
                  <DashedBorder radius={8} />
                  <Plus className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate">Empty swap slot</span>
                </button>
              ))}
          </div>
        )}
      </div>
    </div>
  </article>
  {dropAfter && (
    <div
      className="absolute -bottom-2.5 inset-x-0 h-1 rounded-full z-10 pointer-events-none"
      style={{ backgroundColor: "var(--ch-accent)" }}
    />
  )}
</div>
  );
}
