import type { Dispatch, SetStateAction } from "react";
import type {
  ApiRole,
  CompatibilityResult,
  EngineSummary,
  GpuInfo,
  RunConfig,
  SettingsConfig,
} from "../../types/chassis";
import { fmtCtx, findRoleByTag, resolveRoleColor } from "../../utils/format";

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144] as const;

export function parseContextInput(raw: string): number | null {
  const cleaned = raw.trim().replace(/,/g, "").toLowerCase();
  if (!cleaned) return null;
  const kMatch = cleaned.match(/^(\d+(?:\.\d+)?)k$/);
  if (kMatch) {
    const val = Math.round(Number(kMatch[1]) * 1024);
    return Number.isFinite(val) && val > 0 ? val : null;
  }
  if (/^\d+$/.test(cleaned)) {
    const val = Number(cleaned);
    return Number.isFinite(val) && val > 0 ? val : null;
  }
  return null;
}

export interface GeneralAndPowerSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  engines: EngineSummary[];
  compatMap: Record<string, CompatibilityResult>;
  selectedEngine?: EngineSummary;
  kvOptions: string[];
  gpus: GpuInfo[];
  settings: SettingsConfig;
  apiRoles: ApiRole[];
  suggestedTags: string[];
  nCtxInput: string;
  setNCtxInput: (value: string) => void;
  tagInput: string;
  setTagInput: (value: string) => void;
  commitTagInput: (current: RunConfig, raw: string) => { draft: RunConfig; committed: boolean };
  commitContextInput: (raw: string) => void;
}

export function GeneralAndPowerSection({
  draft,
  setDraft,
  engines,
  compatMap,
  selectedEngine,
  kvOptions,
  gpus,
  settings,
  apiRoles,
  suggestedTags,
  nCtxInput,
  setNCtxInput,
  tagInput,
  setTagInput,
  commitTagInput,
  commitContextInput,
}: GeneralAndPowerSectionProps) {
  const isPresetCtx = (CONTEXT_PRESETS as readonly number[]).includes(draft.runtime.n_ctx);
  return (
<div className="grid grid-cols-2 gap-3">
  <label className="space-y-1 col-span-2">
    <span className="text-[var(--ch-muted)]">Display Name</span>
    <input
      type="text"
      value={draft.display_name ?? ""}
      placeholder={draft.config_id}
      onChange={(e) => setDraft({ ...draft, display_name: e.target.value || null })}
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    />
  </label>

  <label className="space-y-1 col-span-2">
    <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
      <span>Engine</span>
      {(() => {
        const compat = compatMap[draft.engine_component];
        if (!compat) {
          if (selectedEngine && !selectedEngine.matches_hardware) {
            return (
              <span className="px-1.5 py-0.5 rounded ch-pill-err text-[10px]">
                incompatible HW
              </span>
            );
          }
          return null;
        }
        const pill =
          compat.status === "optimal" || compat.status === "compatible"
            ? "ch-pill-ok"
            : compat.status === "missing_prereqs"
              ? "ch-pill-warn"
              : "ch-pill-err";
        return (
          <span className={`px-1.5 py-0.5 rounded text-[10px] ${pill}`}>
            {compat.status}
          </span>
        );
      })()}
    </span>
    <select
      value={draft.engine_component}
      onChange={(e) => setDraft({ ...draft, engine_component: e.target.value })}
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    >
      {!engines.some((e) => e.id === draft.engine_component) && (
        <option value={draft.engine_component}>
          {draft.engine_component} (uninstalled)
        </option>
      )}
      {engines.map((eng) => {
        const compat = compatMap[eng.id];
        const statusLabel = compat
          ? compat.status
          : eng.matches_hardware
            ? "hw ok"
            : "hw mismatch";
        return (
          <option key={eng.id} value={eng.id}>
            {eng.id} — {statusLabel}
            {eng.installed ? "" : " (not installed)"}
          </option>
        );
      })}
    </select>
  </label>

  {/* Context (n_ctx): custom direct entry + preset dropdown */}
  <div className="space-y-1 col-span-2 sm:col-span-1">
    <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
      <span>Context (n_ctx)</span>
      <span className="font-mono text-[10px] text-[var(--ch-muted)]">
        {fmtCtx(draft.runtime.n_ctx)}
      </span>
    </span>
    <div className="flex items-center gap-1.5">
      <input
        type="text"
        inputMode="numeric"
        aria-label="Context length (n_ctx)"
        value={nCtxInput}
        placeholder="e.g. 32768 or 48k"
        onChange={(e) => {
          const raw = e.target.value;
          setNCtxInput(raw);
          const parsed = parseContextInput(raw);
          if (parsed !== null && parsed >= 256) {
            setDraft((prev) =>
              prev
                ? { ...prev, runtime: { ...prev.runtime, n_ctx: parsed } }
                : prev,
            );
          }
        }}
        onBlur={() => commitContextInput(nCtxInput)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            commitContextInput(nCtxInput);
          }
        }}
        className="min-w-0 flex-1 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
      />
      <select
        aria-label="Context presets"
        value={isPresetCtx ? String(draft.runtime.n_ctx) : ""}
        onChange={(e) => {
          if (!e.target.value) return;
          const val = Number(e.target.value);
          if (Number.isFinite(val) && val > 0) {
            setNCtxInput(String(val));
            setDraft((prev) =>
              prev ? { ...prev, runtime: { ...prev.runtime, n_ctx: val } } : prev,
            );
          }
        }}
        className="w-24 shrink-0 px-2 py-1.5 rounded-lg ch-btn font-mono"
      >
        {!isPresetCtx && <option value="">Custom</option>}
        {CONTEXT_PRESETS.map((v) => (
          <option key={v} value={v}>
            {fmtCtx(v)}
          </option>
        ))}
      </select>
    </div>
  </div>

  <label className="space-y-1 col-span-2 sm:col-span-1">
    <span className="text-[var(--ch-muted)]">Reasoning</span>
    <select
      value={draft.reasoning_mode}
      onChange={(e) => setDraft({ ...draft, reasoning_mode: e.target.value })}
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    >
      <option value="off">Off</option>
      <option value="low">Low</option>
      <option value="medium">Medium</option>
      <option value="high">High</option>
      <option value="none">Not Applicable (—)</option>
    </select>
  </label>

  <div className="space-y-1.5 col-span-2">
    <span className="text-[var(--ch-muted)]">
      Tags (API Role tags &amp; custom tags)
    </span>
    <div className="flex flex-wrap gap-1.5 items-center">
      {(draft.tags ?? []).map((tag) => {
        const matched = findRoleByTag(apiRoles, tag);
        const matchedCol = matched ? resolveRoleColor(matched.color) : null;
        return (
          <span
            key={tag}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border"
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
          >
            {tag}
            <button
              type="button"
              aria-label={`Remove tag ${tag}`}
              onClick={() =>
                setDraft({ ...draft, tags: draft.tags.filter((x) => x !== tag) })
              }
            >
              ×
            </button>
          </span>
        );
      })}
      <input
        type="text"
        value={tagInput}
        placeholder="Type + Enter or comma"
        onChange={(e) => {
          const v = e.target.value;
          if (v.endsWith(",") || v.endsWith(" ")) {
            const tag = v.replace(/[, ]+$/, "").trim();
            if (tag && !(draft.tags ?? []).includes(tag)) {
              setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] });
            }
            setTagInput("");
          } else {
            setTagInput(v);
          }
        }}
        onBlur={() => {
          if (tagInput.trim()) {
            setDraft((prev) => (prev ? commitTagInput(prev, tagInput).draft : prev));
            setTagInput("");
          }
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            const tag = tagInput.trim();
            if (tag && !(draft.tags ?? []).includes(tag)) {
              setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] });
            }
            setTagInput("");
          }
        }}
        className="px-2 py-1 rounded-lg ch-btn min-w-32"
      />
    </div>
    <div className="flex flex-wrap gap-1">
      {suggestedTags
        .filter(
          (tag) =>
            !(draft.tags ?? []).some((x) => x.toLowerCase() === tag.toLowerCase()),
        )
        .map((tag) => {
          const matched = findRoleByTag(apiRoles, tag);
          const matchedCol = matched ? resolveRoleColor(matched.color) : null;
          return (
            <button
              key={tag}
              type="button"
              onClick={() =>
                setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] })
              }
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border transition ch-btn-ghost"
              style={
                matchedCol
                  ? {
                      borderColor: `color-mix(in srgb, ${matchedCol} 38%, transparent)`,
                      color: matchedCol,
                    }
                  : { borderColor: "var(--ch-border)" }
              }
            >
              + {tag}
            </button>
          );
        })}
    </div>
  </div>

  <label className="space-y-1 col-span-2 flex items-start gap-2">
    <input
      type="checkbox"
      checked={draft.expose_in_api}
      onChange={(e) => setDraft({ ...draft, expose_in_api: e.target.checked })}
      className="mt-0.5"
    />
    <span>
      <span className="text-[var(--ch-fg)]">
        Expose directly in <code>/v1/models</code>
      </span>
      <br />
      <span className="text-[var(--ch-muted)]">
        API Roles are always listed. Raw Configs are unlisted by default and callable
        by ID.
      </span>
    </span>
  </label>

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Power Profile</span>
    <select
      value={draft.power_profile ?? ""}
      onChange={(e) => setDraft({ ...draft, power_profile: e.target.value || null })}
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    >
      <option value="">Use rig default</option>
      {settings.power_profiles.map((pp) => (
        <option key={pp.id} value={pp.id}>
          {pp.label}
        </option>
      ))}
    </select>
  </label>

  {gpus.length > 0 && (
    <div className="space-y-1.5 col-span-2">
      <span className="text-[var(--ch-muted)]">Per-GPU Power Limits (W)</span>
      <div className="grid grid-cols-2 gap-3">
        {gpus.map((gpu) => (
          <label key={gpu.pci_bus_id} className="space-y-1">
            <span className="text-[var(--ch-muted)]">
              {gpu.pool} · {gpu.name}
            </span>
            <input
              type="number"
              min={0}
              step={1}
              placeholder="Profile default"
              value={draft.power_limits_w?.[gpu.pci_bus_id] ?? ""}
              onChange={(e) =>
                setDraft((prev) => {
                  if (!prev) return prev;
                  const next = { ...(prev.power_limits_w ?? {}) };
                  const v = Number(e.target.value);
                  if (!e.target.value || v === 0) delete next[gpu.pci_bus_id];
                  else next[gpu.pci_bus_id] = v;
                  return { ...prev, power_limits_w: next };
                })
              }
              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>
        ))}
      </div>
      <p className="text-[var(--ch-muted)]">
        Custom limits override the selected power profile when power control is
        enabled. Leave empty or 0 to clear.
      </p>
    </div>
  )}

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Concurrency (parallel)</span>
    <input
      type="number"
      min={1}
      max={16}
      value={draft.runtime.parallel}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: { ...draft.runtime, parallel: Math.max(1, Number(e.target.value)) },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    />
  </label>

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">KV Quant (K)</span>
    <select
      value={draft.runtime.kv_quant.k}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: {
            ...draft.runtime,
            kv_quant: { ...draft.runtime.kv_quant, k: e.target.value },
          },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    >
      {!kvOptions.includes(draft.runtime.kv_quant.k) && (
        <option value={draft.runtime.kv_quant.k}>
          {draft.runtime.kv_quant.k} · custom
        </option>
      )}
      {kvOptions.map((q) => (
        <option key={q} value={q}>
          {q}
        </option>
      ))}
    </select>
  </label>

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">KV Quant (V)</span>
    <select
      value={draft.runtime.kv_quant.v}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: {
            ...draft.runtime,
            kv_quant: { ...draft.runtime.kv_quant, v: e.target.value },
          },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    >
      {!kvOptions.includes(draft.runtime.kv_quant.v) && (
        <option value={draft.runtime.kv_quant.v}>
          {draft.runtime.kv_quant.v} · custom
        </option>
      )}
      {kvOptions.map((q) => (
        <option key={q} value={q}>
          {q}
        </option>
      ))}
    </select>
  </label>

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Offload Strategy</span>
    <select
      value={draft.placement.offload_strategy}
      onChange={(e) =>
        setDraft({
          ...draft,
          placement: {
            ...draft.placement,
            offload_strategy: e.target.value as RunConfig["placement"]["offload_strategy"],
          },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    >
      <option value="vram_only">VRAM Only</option>
      <option value="moe_ram_offload">MoE RAM Offload</option>
      <option value="tiered_ssd_offload">Tiered SSD Offload</option>
    </select>
  </label>

  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Idle TTL (seconds)</span>
    <input
      type="number"
      min={0}
      step={60}
      value={draft.scheduling.ttl_seconds}
      onChange={(e) =>
        setDraft({
          ...draft,
          scheduling: {
            ...draft.scheduling,
            ttl_seconds: Math.max(0, Number(e.target.value)),
          },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    />
  </label>
</div>

  );
}
