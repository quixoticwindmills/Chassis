import { Loader2, SlidersHorizontal, Square } from "lucide-react";
import type { RolesConfig, RunConfig } from "../../types/chassis";
import { placementBadge, shortEngine } from "../../utils/format";
import {
  configAccentColor,
  EMPTY_SLOT_BORDER,
  isModelLoadingState,
  isModelReadyState,
  isModelStoppingState,
  RoleBadges,
} from "./helpers";

export interface ActiveModelsSectionProps {
  activeConfigs: RunConfig[];
  activeIds: string[];
  allConfigs: RunConfig[];
  loadedIds: string[];
  loadingIds: string[];
  modelStates: Record<string, string>;
  roles: RolesConfig | null;
  unloadingAll: boolean;
  unloadingConfigIds: string[];
  loadingConfigId: string | null;
  confirmUnload: boolean;
  onConfirmUnloadChange: (value: boolean) => void;
  onStopConfig: (configId: string) => void | Promise<void>;
  onUnloadAll: () => void | Promise<void>;
  onInspectConfig: (configId: string) => void;
}

export function ActiveModelsSection({
  activeConfigs,
  activeIds,
  allConfigs,
  loadedIds,
  loadingIds,
  modelStates,
  roles,
  unloadingAll,
  unloadingConfigIds,
  loadingConfigId,
  confirmUnload,
  onConfirmUnloadChange,
  onStopConfig,
  onUnloadAll,
  onInspectConfig,
}: ActiveModelsSectionProps) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
        <span>
          Currently Loaded ({loadedIds.length})
          {loadingIds.length > 0 ? ` · ${loadingIds.length} loading` : ""}
        </span>
      </div>
      {activeConfigs.length === 0 && activeIds.length === 0 ? (
        <div
          className="rounded-xl border p-3.5 text-center text-xs text-[var(--ch-muted)]"
          style={{
            backgroundColor: "color-mix(in srgb, var(--ch-bg) 84%, transparent)",
            borderColor: EMPTY_SLOT_BORDER,
          }}
        >
          No models in VRAM right now.
        </div>
      ) : (
        <>
          {activeConfigs.map((s) => {
            const accentHex = configAccentColor(s, roles);
            const rawState = modelStates[s.config_id];
            const isStopping =
              unloadingAll ||
              isModelStoppingState(rawState) ||
              unloadingConfigIds.includes(s.config_id);
            const isLoading =
              !isStopping &&
              (isModelLoadingState(rawState) ||
                (loadingConfigId === s.config_id && !isModelReadyState(rawState)));
            const stateLabel = isStopping ? "unloading" : isLoading ? "loading" : rawState || "ready";
            const toneVar = isStopping
              ? "var(--ch-err)"
              : isLoading
                ? "var(--ch-warn)"
                : "var(--ch-success)";
            return (
              <div
                key={s.config_id}
                className="rounded-xl border p-3 space-y-2"
                style={{
                  borderColor: `color-mix(in srgb, ${toneVar} 38%, transparent)`,
                  borderLeftWidth: accentHex ? "3px" : undefined,
                  borderLeftColor: accentHex ?? undefined,
                  backgroundColor: `color-mix(in srgb, ${toneVar} 5%, var(--ch-card))`,
                }}
              >
                <div className="min-w-0">
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5 min-w-0">
                      {isStopping || isLoading ? (
                        <Loader2
                          className="h-3 w-3 shrink-0 animate-spin"
                          style={{ color: toneVar }}
                        />
                      ) : (
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{ backgroundColor: "var(--ch-success)" }}
                        />
                      )}
                      <span className="text-xs font-semibold truncate">
                        {s.display_name || s.config_id}
                      </span>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded-[4px] text-[10px] font-medium shrink-0 ${
                        isStopping ? "ch-pill-err" : isLoading ? "ch-pill-warn" : "ch-pill-ok"
                      }`}
                    >
                      {isStopping ? "Unloading" : isLoading ? "Loading" : "Loaded"}
                    </span>
                  </div>
                  <RoleBadges config={s} roles={roles} />
                  <div className="text-[11px] font-mono text-[var(--ch-muted)] mt-1 truncate">
                    {shortEngine(s.engine_component)} · {placementBadge(s)} ·{" "}
                    {Math.round(s.runtime.n_ctx / 1024)}K · {stateLabel}
                  </div>
                </div>

                <div className="flex items-center gap-1.5 pt-0.5">
                  <button
                    type="button"
                    onClick={() => onInspectConfig(s.config_id)}
                    title="Modify config settings"
                    className="flex-1 inline-flex items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] ch-btn"
                  >
                    <SlidersHorizontal className="h-3 w-3" /> Modify
                  </button>
                  <button
                    type="button"
                    disabled={isStopping}
                    onClick={() => onStopConfig(s.config_id)}
                    className="flex-1 inline-flex items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] ch-btn hover:text-[var(--ch-err)] disabled:opacity-50"
                  >
                    {isStopping && <Loader2 className="h-3 w-3 animate-spin" />}
                    {isStopping ? "Unloading…" : isLoading ? "Cancel" : "Unload"}
                  </button>
                </div>
              </div>
            );
          })}

          {activeIds
            .filter((id) => !allConfigs.some((s) => s.config_id === id))
            .map((id) => {
              const isStopping =
                unloadingAll ||
                isModelStoppingState(modelStates[id]) ||
                unloadingConfigIds.includes(id);
              const isLoading = !isStopping && isModelLoadingState(modelStates[id]);
              const toneVar = isStopping
                ? "var(--ch-err)"
                : isLoading
                  ? "var(--ch-warn)"
                  : "var(--ch-success)";
              return (
                <div
                  key={id}
                  className="rounded-xl border p-2.5 flex items-center justify-between gap-2 text-xs"
                  style={{
                    borderColor: `color-mix(in srgb, ${toneVar} 35%, transparent)`,
                    backgroundColor: `color-mix(in srgb, ${toneVar} 5%, transparent)`,
                  }}
                >
                  <span className="flex items-center gap-1.5 font-mono truncate">
                    {(isLoading || isStopping) && (
                      <Loader2 className="h-3 w-3 shrink-0 animate-spin" style={{ color: toneVar }} />
                    )}
                    <span className="truncate">{id}</span>
                  </span>
                  <button
                    type="button"
                    disabled={isStopping}
                    onClick={() => onStopConfig(id)}
                    className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] ch-btn hover:text-[var(--ch-err)] disabled:opacity-50"
                  >
                    {isStopping ? "Unloading…" : isLoading ? "Cancel" : "Unload"}
                  </button>
                </div>
              );
            })}

          <button
            type="button"
            disabled={unloadingAll}
            onClick={() => {
              if (!confirmUnload) {
                onConfirmUnloadChange(true);
                return;
              }
              onConfirmUnloadChange(false);
              void onUnloadAll();
            }}
            className="w-full flex items-center justify-center gap-1.5 rounded-lg border py-1.5 text-[11px] transition ch-btn disabled:opacity-70 disabled:cursor-wait"
            style={
              confirmUnload || unloadingAll
                ? {
                    borderColor: "color-mix(in srgb, var(--ch-err) 60%, transparent)",
                    backgroundColor: "color-mix(in srgb, var(--ch-err) 16%, transparent)",
                    color: "var(--ch-err)",
                    fontWeight: 600,
                  }
                : undefined
            }
          >
            {unloadingAll ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Square className="h-3 w-3" />
            )}
            {unloadingAll
              ? "Unloading All VRAM…"
              : confirmUnload
                ? "Click again to Unload All VRAM"
                : "Unload All VRAM"}
          </button>
        </>
      )}
    </div>
  );
}
