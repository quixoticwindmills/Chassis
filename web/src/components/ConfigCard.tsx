import { useEffect, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  Loader2,
  Pencil,
  Play,
  SlidersHorizontal,
  Square,
  Star,
  X,
} from "lucide-react";
import type {
  ApiRole,
  ModelArtifact,
  ModelFamily,
  RunConfig,
} from "../types/chassis";
import { findRoleByTag, fmtBytesGiB, fmtCtx, resolveRoleColor } from "../utils/format";

interface ConfigCardProps {
  config: RunConfig;
  pinnedRoles: ApiRole[];
  allRoles?: ApiRole[];
  artifact?: ModelArtifact;
  family?: ModelFamily;
  isLoaded: boolean;
  isLoading?: boolean;
  measuredDecodeTps?: number | null;
  onInspect: (configId: string) => void;
  onToggleStar: (config: RunConfig) => void;
  onDuplicate: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onSelectTag?: (tag: string) => void;
  onRename?: (config: RunConfig, nextDisplayName: string | null) => Promise<void>;
  draggableCard?: boolean;
  onDragStartCard?: (e: DragEvent<HTMLDivElement>, config: RunConfig) => void;
  onDragEndCard?: () => void;
}

export function ConfigCard({
  config,
  pinnedRoles,
  allRoles,
  artifact,
  family,
  isLoaded,
  isLoading = false,
  measuredDecodeTps,
  onInspect,
  onToggleStar,
  onDuplicate,
  onToggleLaunch,
  onSelectTag,
  onRename,
  draggableCard = false,
  onDragStartCard,
  onDragEndCard,
}: ConfigCardProps) {
  const roleLookup = allRoles ?? pinnedRoles;
  const pinnedRoleIds = new Set(pinnedRoles.map((pr) => pr.id.toLowerCase()));
  const visibleTags = (config.tags ?? []).filter((tag) => !pinnedRoleIds.has(tag.toLowerCase()));

  const quantLabel = artifact?.quant ?? artifact?.format.toUpperCase() ?? "";
  const defaultTitle = family
    ? quantLabel
      ? `${family.name} · ${quantLabel}`
      : family.name
    : config.config_id;
  const title = config.display_name || defaultTitle;

  const sizeLabel =
    artifact && artifact.size_bytes > 0 ? `${fmtBytesGiB(artifact.size_bytes)} GB` : null;
  const metaParts = [
    config.config_id,
    quantLabel ? `${quantLabel}${sizeLabel ? ` (${sizeLabel})` : ""}` : sizeLabel,
    config.runtime.loaded_loras.length ? `${config.runtime.loaded_loras.length} LoRA` : null,
  ].filter(Boolean);
  const metadataLine = metaParts.join(" · ");

  const [renaming, setRenaming] = useState(false);
  const [nameDraft, setNameDraft] = useState(config.display_name ?? "");
  const [savingName, setSavingName] = useState(false);

  useEffect(() => {
    if (!renaming) {
      setNameDraft(config.display_name ?? "");
    }
  }, [config.display_name, renaming]);

  const commitRename = async () => {
    if (!onRename || savingName) {
      setRenaming(false);
      return;
    }
    const trimmed = nameDraft.trim();
    const nextVal = trimmed.length > 0 ? trimmed : null;
    if (nextVal === (config.display_name ?? null)) {
      setRenaming(false);
      return;
    }
    setSavingName(true);
    try {
      await onRename(config, nextVal);
    } finally {
      setSavingName(false);
      setRenaming(false);
    }
  };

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
  const hasTagRow = pinnedRoles.length > 0 || visibleTags.length > 0 || hasWarning;

  return (
    <div
      role="button"
      tabIndex={0}
      draggable={draggableCard && !renaming}
      onDragStart={(e) => {
        if (!draggableCard || renaming) return;
        const target = e.target as HTMLElement | null;
        if (target?.closest("button, input, select, a")) {
          e.preventDefault();
          return;
        }
        onDragStartCard?.(e, config);
      }}
      onDragEnd={() => onDragEndCard?.()}
      onClick={() => {
        if (!renaming) onInspect(config.config_id);
      }}
      onKeyDown={(e) => {
        if (!renaming && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          onInspect(config.config_id);
        }
      }}
      className={`group ch-card ch-card-interactive rounded-xl p-4 cursor-pointer flex flex-col justify-between gap-3 text-left min-w-0 overflow-hidden h-[272px] ${
        draggableCard && !renaming ? "active:cursor-grabbing" : ""
      }`}
    >
      {/* Top: Customizable Title, Metadata Subtitle (config_id · quant (size)), Squared Clickable Tags */}
      <div className="space-y-1.5 min-w-0">
        <div className="h-7 flex items-center justify-between gap-2 min-w-0">
          {renaming ? (
            <div
              className="flex items-center gap-1 flex-1 min-w-0"
              onClick={(e) => e.stopPropagation()}
            >
              <input
                autoFocus
                type="text"
                value={nameDraft}
                placeholder={defaultTitle}
                disabled={savingName}
                onChange={(e) => setNameDraft(e.target.value)}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void commitRename();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    setNameDraft(config.display_name ?? "");
                    setRenaming(false);
                  }
                }}
                onBlur={() => void commitRename()}
                aria-label="Rename config"
                className="flex-1 min-w-0 px-2 py-0.5 rounded-md text-sm font-semibold ch-btn"
              />
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void commitRename()}
                className="p-1 rounded ch-btn-ghost text-[var(--ch-success)] cursor-pointer"
                title="Save name"
              >
                <Check className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  setNameDraft(config.display_name ?? "");
                  setRenaming(false);
                }}
                className="p-1 rounded ch-btn-ghost cursor-pointer"
                title="Cancel rename"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-1.5 min-w-0 flex-1">
              <h3 className="font-semibold text-sm tracking-tight truncate" title={title}>
                {title}
              </h3>
              {onRename && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setNameDraft(config.display_name ?? title);
                    setRenaming(true);
                  }}
                  className="p-1 rounded ch-btn-ghost opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity shrink-0 cursor-pointer"
                  title="Rename config"
                  aria-label={`Rename ${title}`}
                >
                  <Pencil className="w-3 h-3" />
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onToggleStar(config);
            }}
            className="p-1 rounded-md ch-btn-ghost shrink-0 cursor-pointer"
            style={{ color: config.starred ? "var(--ch-accent)" : "var(--ch-muted)" }}
            title={config.starred ? "Remove from Starred" : "Star preferred config"}
          >
            <Star className="w-4 h-4" fill={config.starred ? "currentColor" : "none"} />
          </button>
        </div>

        {/* Metadata line under title, above tags */}
        <div
          className="text-[11px] font-mono text-[var(--ch-muted)] truncate tnum"
          title={metadataLine}
        >
          {metadataLine}
        </div>

        {/* Squared Clickable Tags (no # prefix) */}
        {hasTagRow ? (
          <div
            className="h-6 flex items-center gap-1.5 overflow-hidden flex-nowrap"
            onClick={(e) => e.stopPropagation()}
          >
            {pinnedRoles.map((pr) => {
              const roleCol = resolveRoleColor(pr.color);
              return (
                <button
                  key={pr.id}
                  type="button"
                  onClick={() => onSelectTag?.(pr.id)}
                  className={`inline-flex items-center px-1.5 py-0.5 rounded-[4px] text-[11px] font-medium border transition whitespace-nowrap shrink-0 ${
                    onSelectTag ? "cursor-pointer hover:brightness-110" : "cursor-default"
                  }`}
                  style={{
                    backgroundColor: `color-mix(in srgb, ${roleCol} 16%, transparent)`,
                    borderColor: `color-mix(in srgb, ${roleCol} 38%, transparent)`,
                    color: roleCol,
                  }}
                  title={
                    onSelectTag
                      ? `Filter Configs tagged ${pr.id}`
                      : `Pinned API Role: ${pr.id}`
                  }
                >
                  {pr.label}
                </button>
              );
            })}
            {visibleTags.map((tag) => {
              const matchedRole = findRoleByTag(roleLookup, tag);
              const matchedCol = matchedRole ? resolveRoleColor(matchedRole.color) : null;
              return (
                <button
                  key={tag}
                  type="button"
                  onClick={() => onSelectTag?.(tag)}
                  className={`px-1.5 py-0.5 rounded-[4px] text-[11px] font-mono border transition whitespace-nowrap shrink-0 ${
                    onSelectTag ? "cursor-pointer hover:brightness-110" : "cursor-default"
                  }`}
                  style={
                    matchedCol
                      ? {
                          borderColor: `color-mix(in srgb, ${matchedCol} 45%, transparent)`,
                          backgroundColor: `color-mix(in srgb, ${matchedCol} 8%, transparent)`,
                          color: matchedCol,
                        }
                      : {
                          borderColor: "var(--ch-border)",
                          color: "var(--ch-muted)",
                        }
                  }
                  title={onSelectTag ? `Filter Configs tagged ${tag}` : `Tag: ${tag}`}
                >
                  {tag}
                </button>
              );
            })}
            {hasWarning && (
              <span
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-[4px] text-[11px] font-medium ch-pill-warn whitespace-nowrap shrink-0"
                title={config.drift_reasons.join("; ") || warningText}
              >
                <AlertTriangle className="w-3 h-3" />
                {warningText}
              </span>
            )}
          </div>
        ) : (
          <div className="h-6" aria-hidden="true" />
        )}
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
      </div>

      {/* Actions: Modify, Duplicate, Prominent Green Launch */}
      <div
        className="flex flex-nowrap items-center justify-between gap-2 pt-1.5 border-t ch-divider"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onInspect(config.config_id)}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap cursor-pointer"
            title="Modify run & sampler settings and simulate memory"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
            <span>Modify</span>
          </button>
          <button
            type="button"
            onClick={() => onDuplicate(config)}
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs ch-btn-ghost whitespace-nowrap cursor-pointer"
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
          className={`inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold tracking-wide whitespace-nowrap shrink-0 cursor-pointer min-w-[96px] ${
            isLoading ? "ch-pill-warn cursor-wait" : isLoaded ? "ch-btn-running" : "ch-btn-launch"
          }`}
        >
          {isLoading ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              <span>Loading…</span>
            </>
          ) : isLoaded ? (
            <>
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>Running</span>
            </>
          ) : (
            <>
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Launch</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
