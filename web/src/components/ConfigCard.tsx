import type { CSSProperties } from "react";
import { AlertTriangle, Check, Copy, Loader2, Play, SlidersHorizontal, Square, Star } from "lucide-react";
import type {
  MemorySimulation,
  ModelArtifact,
  ApiRole,
  RunConfig,
} from "../types/chassis";
import { findRoleByTag, fmtCtx } from "../utils/format";
import { MemoryBar } from "./MemoryBar";

interface ConfigCardProps {
  config: RunConfig;
  pinnedRoles: ApiRole[];
  allRoles?: ApiRole[];
  artifact?: ModelArtifact;
  memorySim: MemorySimulation;
  isLoaded: boolean;
  isLoading?: boolean;
  measuredDecodeTps?: number | null;
  onInspect: (configId: string, tab: "overview" | "modify") => void;
  onToggleStar: (config: RunConfig) => void;
  onDuplicate: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
}

export function ConfigCard({
  config,
  pinnedRoles,
  allRoles,
  artifact,
  memorySim,
  isLoaded,
  isLoading = false,
  measuredDecodeTps,
  onInspect,
  onToggleStar,
  onDuplicate,
  onToggleLaunch,
}: ConfigCardProps) {
  const primaryRole = pinnedRoles[0] ?? null;
  const roleLookup = allRoles ?? pinnedRoles;
  const pinnedRoleIds = new Set(pinnedRoles.map((pr) => pr.id.toLowerCase()));
  const visibleTags = (config.tags ?? []).filter((tag) => !pinnedRoleIds.has(tag.toLowerCase()));
  const title = config.display_name || config.config_id;
  const variantSubtitle = artifact
    ? `${artifact.quant ?? artifact.format.toUpperCase()}${config.runtime.loaded_loras.length ? ` · ${config.runtime.loaded_loras.length} LoRA` : ""}`
    : config.artifact_id;

  const reasoningLabel =
    !config.reasoning_mode || config.reasoning_mode === "none"
      ? "—"
      : config.reasoning_mode.charAt(0).toUpperCase() + config.reasoning_mode.slice(1);

  const gpuCount = Math.max(1, config.placement.gpus.length);
  const engineShort = config.engine_component.includes(":")
    ? config.engine_component.split(":")[1] === "baseline"
      ? config.engine_component.split(":")[0]
      : config.engine_component
    : config.engine_component;

  const hasWarning = config.status === "needs_recalibration" || config.tight_headroom_warning;
  const warningText =
    config.status === "needs_recalibration" ? "Needs recalibration" : "Tight VRAM headroom";

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => onInspect(config.config_id, "overview")}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onInspect(config.config_id, "overview");
        }
      }}
      style={primaryRole ? ({ "--role-color": primaryRole.color } as CSSProperties) : undefined}
      className="ch-role-card rounded-xl p-4 cursor-pointer flex flex-col justify-between gap-3.5 text-left min-w-0 overflow-hidden"
    >
      {/* Top: Title, pinned Role pills, subordinate #tag chips, Star */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex items-center gap-1.5 flex-wrap">
            <h3 className="font-semibold text-sm tracking-tight truncate">{title}</h3>
            {pinnedRoles.map((pr) => (
              <span
                key={pr.id}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium"
                style={{
                  backgroundColor: `color-mix(in srgb, ${pr.color} 18%, transparent)`,
                  color: pr.color,
                }}
                title={`Pinned API Role: ${pr.id}`}
              >
                <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: pr.color }} />
                {pr.label} <Check className="w-3 h-3" />
              </span>
            ))}
            {visibleTags.map((tag) => {
              const matchedRole = findRoleByTag(roleLookup, tag);
              return (
                <span
                  key={tag}
                  className="px-1.5 py-0.5 rounded-md text-[11px] font-mono border"
                  style={
                    matchedRole
                      ? {
                          borderColor: `color-mix(in srgb, ${matchedRole.color} 45%, transparent)`,
                          backgroundColor: `color-mix(in srgb, ${matchedRole.color} 7%, transparent)`,
                          color: matchedRole.color,
                        }
                      : {
                          borderColor: "var(--ch-border)",
                          color: "var(--ch-muted)",
                        }
                  }
                  title={matchedRole ? `Matches API Role: ${matchedRole.label}` : `Tag: ${tag}`}
                >
                  #{tag}
                </span>
              );
            })}
            {hasWarning && (
              <span
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium ch-pill-warn"
                title={config.drift_reasons.join("; ") || warningText}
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
            onToggleStar(config);
          }}
          className="p-1 rounded-md ch-btn-ghost shrink-0"
          style={{ color: config.starred ? "var(--ch-accent)" : "var(--ch-muted)" }}
          title={config.starred ? "Remove from Starred" : "Star preferred config"}
        >
          <Star className="w-4 h-4" fill={config.starred ? "currentColor" : "none"} />
        </button>
      </div>

      {/* Two Clean Read-Only Bands: Run + Execution */}
      <div className="space-y-2.5 pt-2 border-t ch-divider text-xs tnum">
        {/* Band 1: Run (Speed, Context, Reasoning) */}
        <div className="grid grid-cols-3 gap-3">
          <div className="min-w-0">
            <div className="text-[var(--ch-muted)]">Speed</div>
            <div className="font-semibold font-mono mt-0.5 truncate text-[var(--ch-fg)]">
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
            <div className="font-semibold font-mono mt-0.5 truncate">{fmtCtx(config.runtime.n_ctx)}</div>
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
            onClick={() => onInspect(config.config_id, "modify")}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap"
            title="Modify run & sampler settings and simulate memory"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
            <span>Modify</span>
          </button>
          <button
            type="button"
            onClick={() => onDuplicate(config)}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap"
            title="Duplicate config for A/B testing"
          >
            <Copy className="w-3.5 h-3.5 shrink-0" />
            <span>Duplicate</span>
          </button>
        </div>

        <button
          type="button"
          disabled={isLoading}
          onClick={() => onToggleLaunch(config, isLoaded)}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap shrink-0 ${
            isLoading ? "ch-pill-warn cursor-wait" : isLoaded ? "ch-btn-running" : "ch-btn-primary"
          }`}
        >
          {isLoading ? (
            <>
              <Loader2 className="w-3 h-3 animate-spin" />
              <span>Loading…</span>
            </>
          ) : isLoaded ? (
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
