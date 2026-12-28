import type { CSSProperties } from "react";
import { AlertTriangle, Check, Copy, Play, SlidersHorizontal, Square, Star } from "lucide-react";
import type {
  MemorySimulation,
  ModelArtifact,
  RoleDefinition,
  SlotConfig,
} from "../types/chassis";
import { fmtCtx } from "../utils/format";
import { MemoryBar } from "./MemoryBar";

interface SlotCardProps {
  slot: SlotConfig;
  role: RoleDefinition;
  artifact?: ModelArtifact;
  memorySim: MemorySimulation;
  isLoaded: boolean;
  isPinnedRole: boolean;
  measuredDecodeTps?: number | null;
  onInspect: (slotId: string, tab: "overview" | "modify") => void;
  onToggleStar: (slot: SlotConfig) => void;
  onDuplicate: (slot: SlotConfig) => void;
  onToggleLaunch: (slot: SlotConfig, currentlyLoaded: boolean) => void;
}

export function SlotCard({
  slot,
  role,
  artifact,
  memorySim,
  isLoaded,
  isPinnedRole,
  measuredDecodeTps,
  onInspect,
  onToggleStar,
  onDuplicate,
  onToggleLaunch,
}: SlotCardProps) {
  const title = slot.display_name || slot.slot_id;
  const variantSubtitle = artifact
    ? `${artifact.quant ?? artifact.format.toUpperCase()}${slot.runtime.loaded_loras.length ? ` · ${slot.runtime.loaded_loras.length} LoRA` : ""}`
    : slot.artifact_id;

  const reasoningLabel =
    !slot.reasoning_mode || slot.reasoning_mode === "none"
      ? "—"
      : slot.reasoning_mode.charAt(0).toUpperCase() + slot.reasoning_mode.slice(1);

  const gpuCount = Math.max(1, slot.placement.gpus.length);
  const engineShort = slot.engine_component.includes(":")
    ? slot.engine_component.split(":")[1] === "baseline"
      ? slot.engine_component.split(":")[0]
      : slot.engine_component
    : slot.engine_component;

  const hasWarning = slot.status === "needs_recalibration" || slot.tight_headroom_warning;
  const warningText =
    slot.status === "needs_recalibration" ? "Needs recalibration" : "Tight VRAM headroom";

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => onInspect(slot.slot_id, "overview")}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onInspect(slot.slot_id, "overview");
        }
      }}
      style={{ "--role-color": role.color } as CSSProperties}
      className="ch-role-card rounded-xl p-4 cursor-pointer flex flex-col justify-between gap-3.5 text-left min-w-0 overflow-hidden"
    >
      {/* Top: Title, clean Role Badge (NO 'API:' text), Star */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="font-semibold text-sm tracking-tight truncate">{title}</h3>
            <span
              className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium"
              style={{
                backgroundColor: `color-mix(in srgb, ${role.color} 18%, transparent)`,
                color: role.color,
              }}
              title={isPinnedRole ? `Active launch config for ${role.label}` : role.label}
            >
              <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: role.color }} />
              {role.label}
              {isPinnedRole && <Check className="w-3 h-3" />}
            </span>
            {hasWarning && (
              <span
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium ch-pill-warn"
                title={slot.drift_reasons.join("; ") || warningText}
              >
                <AlertTriangle className="w-3 h-3" />
                {warningText}
              </span>
            )}
          </div>
          <div className="text-xs truncate text-[var(--ch-muted)]">{variantSubtitle}</div>
        </div>

        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onToggleStar(slot);
          }}
          className="p-1 rounded-md ch-btn-ghost shrink-0"
          style={{ color: slot.starred ? "var(--ch-warn)" : "var(--ch-muted)" }}
          title={slot.starred ? "Remove from Starred" : "Star preferred launch"}
        >
          <Star className="w-4 h-4" fill={slot.starred ? "currentColor" : "none"} />
        </button>
      </div>

      {/* Two Clean Read-Only Bands: Run + Execution */}
      <div className="space-y-2.5 pt-2 border-t ch-divider text-xs tnum">
        {/* Band 1: Run (Speed, Context, Reasoning) */}
        <div className="grid grid-cols-3 gap-3">
          <div className="min-w-0">
            <div className="text-[var(--ch-muted)]">Speed</div>
            <div className="font-semibold font-mono mt-0.5 truncate" style={{ color: role.color }}>
              {measuredDecodeTps != null ? (
                <>
                  {measuredDecodeTps.toFixed(0)}{" "}
                  <span className="font-normal text-[var(--ch-muted)]">t/s</span>
                </>
              ) : (
                <span className="text-[var(--ch-muted)] font-normal">Unbench</span>
              )}
            </div>
          </div>
          <div className="min-w-0">
            <div className="text-[var(--ch-muted)]">Context</div>
            <div className="font-semibold font-mono mt-0.5 truncate">{fmtCtx(slot.runtime.n_ctx)}</div>
          </div>
          <div className="min-w-0">
            <div className="text-[var(--ch-muted)]">Reasoning</div>
            <div className="font-semibold mt-0.5 truncate">{reasoningLabel}</div>
          </div>
        </div>

        {/* Band 2: Execution (Engine, GPUs) */}
        <div className="grid grid-cols-3 gap-2 pt-2 border-t ch-divider">
          <div className="col-span-2 min-w-0">
            <div className="text-[var(--ch-muted)]">Engine</div>
            <div className="font-medium truncate mt-0.5">{engineShort}</div>
          </div>
          <div>
            <div className="text-[var(--ch-muted)]">GPUs</div>
            <div className="font-semibold font-mono mt-0.5">
              {gpuCount} GPU{gpuCount > 1 ? "s" : ""}
            </div>
          </div>
        </div>

        {/* Compact Segmented Model vs KV Memory Bar */}
        <div className="pt-1">
          <MemoryBar sim={memorySim} compact />
        </div>
      </div>

      {/* Actions: Modify, Duplicate, Launch */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 pt-1"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onInspect(slot.slot_id, "modify")}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap"
            title="Modify run & sampler settings and simulate memory"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
            <span>Modify</span>
          </button>
          <button
            type="button"
            onClick={() => onDuplicate(slot)}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap"
            title="Duplicate config for A/B testing"
          >
            <Copy className="w-3.5 h-3.5 shrink-0" />
            <span>Duplicate</span>
          </button>
        </div>

        <button
          type="button"
          onClick={() => onToggleLaunch(slot, isLoaded)}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap shrink-0 ${
            isLoaded ? "ch-btn-running" : "ch-btn-primary"
          }`}
        >
          {isLoaded ? (
            <>
              <Square className="w-3 h-3 fill-current" />
              <span>Running</span>
            </>
          ) : (
            <>
              <Play className="w-3 h-3 fill-current" />
              <span>Launch</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
