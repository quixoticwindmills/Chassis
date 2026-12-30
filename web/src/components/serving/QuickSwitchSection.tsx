import { useState } from "react";
import {
  GripVertical,
  Loader2,
  Play,
  Plus,
  Search,
  Square,
  Star,
  X,
} from "lucide-react";
import type { RolesConfig, RunConfig } from "../../types/chassis";
import { DashedBorder } from "../DashedBorder";
import { placementBadge, shortEngine } from "../../utils/format";
import {
  configAccentColor,
  QUICK_SWITCH_EXTRAS_STORAGE,
  QUICK_SWITCH_MIN_SLOTS,
  QUICK_SWITCH_ORDER_STORAGE,
  readStringListStorage,
  RoleBadges,
  isModelLoadingState,
  isModelReadyState,
} from "./helpers";

export interface QuickSwitchSectionProps {
  enabledConfigs: RunConfig[];
  roles: RolesConfig | null;
  modelStates: Record<string, string>;
  loadingConfigId: string | null;
  onLoad: (config: RunConfig) => void | Promise<void>;
  onStopConfig: (configId: string) => void | Promise<void>;
  onInspectConfig: (configId: string) => void;
}

export function QuickSwitchSection({
  enabledConfigs,
  roles,
  modelStates,
  loadingConfigId,
  onLoad,
  onStopConfig,
  onInspectConfig,
}: QuickSwitchSectionProps) {
  const [quickSwitchExtras, setQuickSwitchExtras] = useState<string[]>(() =>
    readStringListStorage(QUICK_SWITCH_EXTRAS_STORAGE),
  );
  const [quickSwitchOrder, setQuickSwitchOrder] = useState<string[]>(() =>
    readStringListStorage(QUICK_SWITCH_ORDER_STORAGE),
  );
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerSearch, setPickerSearch] = useState("");
  const [dragRowId, setDragRowId] = useState<string | null>(null);
  const [rowDropTarget, setRowDropTarget] = useState<{
    id: string;
    pos: "before" | "after";
  } | null>(null);
  const [externalDropOver, setExternalDropOver] = useState(false);

  const persistQuickSwitchExtras = (next: string[]) => {
    setQuickSwitchExtras(next);
    try {
      window.localStorage.setItem(QUICK_SWITCH_EXTRAS_STORAGE, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  };

  const persistQuickSwitchOrder = (next: string[]) => {
    setQuickSwitchOrder(next);
    try {
      window.localStorage.setItem(QUICK_SWITCH_ORDER_STORAGE, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  };

  const addQuickSwitchExtra = (configId: string) => {
    if (!quickSwitchExtras.includes(configId)) {
      persistQuickSwitchExtras([...quickSwitchExtras, configId]);
    }
  };

  const removeQuickSwitchExtra = (configId: string) => {
    persistQuickSwitchExtras(quickSwitchExtras.filter((id) => id !== configId));
    persistQuickSwitchOrder(quickSwitchOrder.filter((id) => id !== configId));
  };

  // Quick Switch list: automatically includes every API-role-pinned config + user-added extras
  const rolePinnedIds: string[] = [];
  for (const r of roles?.roles ?? []) {
    if (r.config_id && !rolePinnedIds.includes(r.config_id)) {
      rolePinnedIds.push(r.config_id);
    }
  }
  const rolePinnedSet = new Set(rolePinnedIds);
  const quickSwitchIdSet = new Set<string>([...rolePinnedIds, ...quickSwitchExtras]);
  const orderRank = new Map(quickSwitchOrder.map((id, idx) => [id, idx]));
  const roleRank = new Map(rolePinnedIds.map((id, idx) => [id, idx]));
  const quickSwitchConfigs = enabledConfigs
    .filter((s) => quickSwitchIdSet.has(s.config_id))
    .sort((a, b) => {
      const oa = orderRank.get(a.config_id);
      const ob = orderRank.get(b.config_id);
      if (oa !== undefined && ob !== undefined) return oa - ob;
      if (oa !== undefined) return -1;
      if (ob !== undefined) return 1;
      const ra = roleRank.get(a.config_id);
      const rb = roleRank.get(b.config_id);
      if (ra !== undefined && rb !== undefined) return ra - rb;
      if (ra !== undefined) return -1;
      if (rb !== undefined) return 1;
      return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
    });
  const emptyQuickSwitchSlots = Math.max(0, QUICK_SWITCH_MIN_SLOTS - quickSwitchConfigs.length);

  const pickerCandidates = enabledConfigs
    .filter((s) => {
      if (quickSwitchIdSet.has(s.config_id)) return false;
      const q = pickerSearch.trim().toLowerCase();
      if (!q) return true;
      return `${s.display_name ?? ""} ${s.config_id} ${s.engine_component} ${(s.tags ?? []).join(" ")}`
        .toLowerCase()
        .includes(q);
    })
    .sort((a, b) => {
      if (a.starred !== b.starred) return a.starred ? -1 : 1;
      return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
    });

  const handleReorderQuickSwitch = (targetId: string, pos: "before" | "after") => {
    if (!dragRowId || dragRowId === targetId) return;
    const ids = quickSwitchConfigs.map((c) => c.config_id);
    const fromIdx = ids.indexOf(dragRowId);
    if (fromIdx < 0) return;
    const next = [...ids];
    const [moved] = next.splice(fromIdx, 1);
    const targetIdx = next.indexOf(targetId);
    if (targetIdx < 0) return;
    next.splice(pos === "before" ? targetIdx : targetIdx + 1, 0, moved);
    persistQuickSwitchOrder(next);
  };

  const openPicker = () => {
    setPickerSearch("");
    setPickerOpen(true);
  };

  return (
    <>
      {/* Quick Switch List (auto-includes API Role configs + curatable extras, min 3 slots, scrollable) */}
      <div
        className="relative border-t ch-divider pt-3 space-y-2 rounded-lg transition"
        style={
          externalDropOver
            ? {
                outline: "2px dashed var(--ch-accent)",
                outlineOffset: "4px",
              }
            : undefined
        }
        onDragOver={(e) => {
          if (dragRowId) return;
          if (!e.dataTransfer.types.includes("application/x-chassis-config")) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
          setExternalDropOver(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setExternalDropOver(false);
          }
        }}
        onDrop={(e) => {
          if (dragRowId) return;
          const droppedId = e.dataTransfer.getData("application/x-chassis-config");
          setExternalDropOver(false);
          if (!droppedId) return;
          e.preventDefault();
          if (enabledConfigs.some((c) => c.config_id === droppedId)) {
            addQuickSwitchExtra(droppedId);
          }
        }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
            Quick Switch ({quickSwitchConfigs.length})
          </div>
          <button
            type="button"
            onClick={openPicker}
            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] ch-btn cursor-pointer"
            title="Add a Config to Quick Switch"
          >
            <Plus className="h-3 w-3" />
            <span>Add</span>
          </button>
        </div>

        <div className="max-h-[278px] overflow-y-auto pr-0.5 space-y-1.5">
          {quickSwitchConfigs.map((s) => {
            const isRolePinned = rolePinnedSet.has(s.config_id);
            const accentHex = configAccentColor(s, roles);
            const rawState = modelStates[s.config_id];
            const isReady = isModelReadyState(rawState);
            const isBusy =
              loadingConfigId === s.config_id || (!isReady && isModelLoadingState(rawState));
            const isDragging = dragRowId === s.config_id;
            const dropBefore =
              dragRowId !== null &&
              dragRowId !== s.config_id &&
              rowDropTarget?.id === s.config_id &&
              rowDropTarget.pos === "before";
            const dropAfter =
              dragRowId !== null &&
              dragRowId !== s.config_id &&
              rowDropTarget?.id === s.config_id &&
              rowDropTarget.pos === "after";

            return (
              <div
                key={s.config_id}
                draggable={quickSwitchConfigs.length > 1}
                onDragStart={(e) => {
                  const target = e.target as HTMLElement | null;
                  if (target?.closest("button, input, select, a")) {
                    e.preventDefault();
                    return;
                  }
                  setDragRowId(s.config_id);
                  e.dataTransfer.effectAllowed = "move";
                  e.dataTransfer.setData("text/plain", s.config_id);
                }}
                onDragEnd={() => {
                  setDragRowId(null);
                  setRowDropTarget(null);
                }}
                onDragOver={(e) => {
                  if (!dragRowId || dragRowId === s.config_id) return;
                  e.preventDefault();
                  e.stopPropagation();
                  e.dataTransfer.dropEffect = "move";
                  const rect = e.currentTarget.getBoundingClientRect();
                  const pos: "before" | "after" =
                    e.clientY < rect.top + rect.height / 2 ? "before" : "after";
                  setRowDropTarget((cur) =>
                    cur?.id === s.config_id && cur.pos === pos ? cur : { id: s.config_id, pos },
                  );
                }}
                onDragLeave={(e) => {
                  if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                    setRowDropTarget((cur) => (cur?.id === s.config_id ? null : cur));
                  }
                }}
                onDrop={(e) => {
                  if (!dragRowId || dragRowId === s.config_id) return;
                  e.preventDefault();
                  e.stopPropagation();
                  const pos =
                    rowDropTarget?.id === s.config_id ? rowDropTarget.pos : "after";
                  handleReorderQuickSwitch(s.config_id, pos);
                  setDragRowId(null);
                  setRowDropTarget(null);
                }}
                className={`relative h-[64px] shrink-0 rounded-lg border ch-divider px-2.5 py-1.5 flex items-center justify-between gap-2 transition ch-card select-none ${
                  quickSwitchConfigs.length > 1 ? "cursor-grab active:cursor-grabbing" : ""
                } ${isDragging ? "opacity-45" : ""}`}
                style={
                  isRolePinned && accentHex
                    ? {
                        borderLeftWidth: "3px",
                        borderLeftColor: accentHex,
                      }
                    : undefined
                }
              >
                {dropBefore && (
                  <div
                    className="absolute -top-1 inset-x-1 h-0.5 rounded-full pointer-events-none"
                    style={{ backgroundColor: "var(--ch-accent)" }}
                  />
                )}
                {dropAfter && (
                  <div
                    className="absolute -bottom-1 inset-x-1 h-0.5 rounded-full pointer-events-none"
                    style={{ backgroundColor: "var(--ch-accent)" }}
                  />
                )}

                <div className="flex items-center gap-1.5 min-w-0 flex-1 overflow-hidden">
                  {quickSwitchConfigs.length > 1 && (
                    <GripVertical className="h-3.5 w-3.5 text-[var(--ch-muted)] shrink-0 opacity-55" />
                  )}
                  <div className="min-w-0 flex-1 flex flex-col justify-center overflow-hidden">
                    <button
                      type="button"
                      onClick={() => onInspectConfig(s.config_id)}
                      className="block max-w-full text-left text-xs font-medium truncate hover:underline cursor-pointer"
                      title="Open Config editor"
                    >
                      {s.display_name || s.config_id}
                    </button>
                    <div className="h-4 flex items-center overflow-hidden">
                      <RoleBadges config={s} roles={roles} />
                    </div>
                    <div className="text-[10px] font-mono text-[var(--ch-muted)] truncate">
                      {shortEngine(s.engine_component)} · {placementBadge(s)} ·{" "}
                      {Math.round(s.runtime.n_ctx / 1024)}K
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  {isReady ? (
                    <button
                      type="button"
                      onClick={() => onStopConfig(s.config_id)}
                      className="inline-flex items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium ch-btn-running cursor-pointer w-[74px]"
                      title="Model is loaded — click to unload"
                    >
                      <Square className="h-2.5 w-2.5 fill-current" />
                      <span>Loaded</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={loadingConfigId !== null}
                      onClick={() => onLoad(s)}
                      className={`inline-flex items-center justify-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-semibold cursor-pointer disabled:opacity-50 w-[74px] ${
                        isBusy ? "ch-pill-warn cursor-wait" : "ch-btn-launch"
                      }`}
                    >
                      {isBusy ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Play className="h-3 w-3 fill-current" />
                      )}
                      <span>{isBusy ? "Loading" : "Load"}</span>
                    </button>
                  )}

                  {!isRolePinned && (
                    <button
                      type="button"
                      onClick={() => removeQuickSwitchExtra(s.config_id)}
                      className="p-1 rounded ch-btn-ghost cursor-pointer"
                      title="Remove from Quick Switch"
                      aria-label={`Remove ${s.display_name || s.config_id} from Quick Switch`}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>
            );
          })}

          {/* Pad up to 4 slots with clickable flat light-grey bordered empty slots */}
          {Array.from({ length: emptyQuickSwitchSlots }).map((_, idx) => (
            <button
              key={`empty-qs-${idx}`}
              type="button"
              onClick={openPicker}
              className="w-full h-[64px] shrink-0 rounded-lg ch-empty-slot px-3 flex items-center justify-center gap-1.5 text-[11px] text-[var(--ch-muted)] hover:text-[var(--ch-fg)] hover:brightness-110 transition cursor-pointer shadow-inner"
              style={{
                backgroundColor: "color-mix(in srgb, var(--ch-bg) 84%, transparent)",
              }}
            >
              <DashedBorder radius={8} />
              <Plus className="h-3 w-3 shrink-0" />
              <span>Empty quick switch slot</span>
            </button>
          ))}

          {/* Trailing add slot when already >= 4 items */}
          {emptyQuickSwitchSlots === 0 && (
            <button
              type="button"
              onClick={openPicker}
              className="w-full h-[64px] shrink-0 rounded-lg ch-empty-slot px-3 flex items-center justify-center gap-1.5 text-[11px] text-[var(--ch-muted)] hover:text-[var(--ch-fg)] hover:brightness-110 transition cursor-pointer"
              style={{
                backgroundColor: "color-mix(in srgb, var(--ch-bg) 84%, transparent)",
              }}
            >
              <DashedBorder radius={8} />
              <Plus className="h-3 w-3" />
              <span>Add to Quick Switch</span>
            </button>
          )}
        </div>
      </div>

      {/* Quick Switch Config Picker Overlay */}
      {pickerOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Add Config to Quick Switch"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setPickerOpen(false);
          }}
        >
          <div
            className="w-full max-w-md ch-card rounded-xl overflow-hidden shadow-2xl flex flex-col max-h-[80vh]"
            style={{ backgroundColor: "var(--ch-card)" }}
          >
            <div className="px-5 py-3.5 border-b ch-divider flex items-center justify-between gap-3">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold truncate">Add Config to Quick Switch</h3>
                <p className="text-[11px] text-[var(--ch-muted)] mt-0.5">
                  API Role configs are included automatically. Pick any extra Config to pin here.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPickerOpen(false)}
                aria-label="Close quick switch picker"
                className="p-1.5 rounded-lg ch-btn shrink-0 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="px-5 py-3 border-b ch-divider">
              <label className="flex items-center gap-2 rounded-lg border px-3 ch-btn">
                <Search className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0" />
                <input
                  autoFocus
                  value={pickerSearch}
                  onChange={(e) => setPickerSearch(e.target.value)}
                  placeholder="Search available Configs…"
                  className="bg-transparent outline-none text-xs py-1.5 w-full"
                />
              </label>
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-[var(--ch-border)]">
              {pickerCandidates.length === 0 ? (
                <div className="px-5 py-10 text-center text-xs text-[var(--ch-muted)]">
                  All enabled Configs are already on Quick Switch.
                </div>
              ) : (
                pickerCandidates.map((c) => (
                  <div
                    key={c.config_id}
                    className="px-5 py-3 flex items-center justify-between gap-3 text-xs hover:bg-[var(--ch-surface)] transition-colors"
                  >
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {c.starred && (
                          <Star
                            className="w-3 h-3 shrink-0"
                            style={{ color: "var(--ch-accent)" }}
                            fill="currentColor"
                          />
                        )}
                        <span className="font-medium truncate">
                          {c.display_name || c.config_id}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono text-[var(--ch-muted)] truncate">
                        {shortEngine(c.engine_component)} · {placementBadge(c)} ·{" "}
                        {Math.round(c.runtime.n_ctx / 1024)}K
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        addQuickSwitchExtra(c.config_id);
                        setPickerOpen(false);
                      }}
                      className="px-3 py-1.5 rounded-lg ch-btn-primary shrink-0 font-medium text-xs cursor-pointer"
                    >
                      Add
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
