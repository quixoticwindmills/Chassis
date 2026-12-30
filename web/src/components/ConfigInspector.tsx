import { useEffect, useState } from "react";
import { Check, Copy, Play, Save, Square, Trash2, X } from "lucide-react";
import { api } from "../api/client";
import type {
  ChatTemplateRecord,
  CompatibilityResult,
  EngineSummary,
  HardwareProfile,
  LoraRecord,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  SettingsConfig,
  RunConfig,
} from "../types/chassis";
import {
  estimateClientMemory,
  findRoleByTag,
  fmtCtx,
  fmtGiB,
  kvOptionsForEngine,
  resolveRoleColor,
} from "../utils/format";
import { MemoryBar } from "./MemoryBar";

const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144] as const;

function parseContextInput(raw: string): number | null {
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

interface ConfigInspectorProps {
  config: RunConfig | null;
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  artifact?: ModelArtifact;
  family?: ModelFamily;
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  engines: EngineSummary[];
  isLoaded: boolean;
  onClose: () => void;
  onSaveConfig: (updated: RunConfig) => Promise<void>;
  onDeleteConfig: (configId: string) => Promise<void>;
  onDuplicateConfig: (config: RunConfig) => void;
  onPinToRole: (roleId: string, configId: string) => Promise<void>;
  onUnpinRole?: (roleId: string) => Promise<void>;
  allConfigs?: RunConfig[];
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onOpenVariant: (familyId: string, artifactId: string) => void;
  onToast: (msg: string) => void;
}

export function ConfigInspector({
  config,
  hardware,
  settings,
  roles,
  artifact,
  family,
  templates,
  loras,
  engines,
  isLoaded,
  onClose,
  onSaveConfig,
  onDeleteConfig,
  onDuplicateConfig,
  onPinToRole,
  onUnpinRole,
  allConfigs = [],
  onToggleLaunch,
  onOpenVariant,
  onToast,
}: ConfigInspectorProps) {
  const [draft, setDraft] = useState<RunConfig | null>(config);
  const [saving, setSaving] = useState(false);
  const [sim, setSim] = useState<MemorySimulation | null>(null);
  const [compatMap, setCompatMap] = useState<Record<string, CompatibilityResult>>({});
  const [compatibleLoras, setCompatibleLoras] = useState<LoraRecord[] | null>(null);
  const [nCtxInput, setNCtxInput] = useState<string>(config ? String(config.runtime.n_ctx) : "");
  const [stripParamsDraft, setStripParamsDraft] = useState<string>(
    config?.runtime.strip_params.join(", ") ?? "",
  );
  const [extraArgsDraft, setExtraArgsDraft] = useState<string>(
    config?.runtime.extra_args.join(" ") ?? "",
  );
  const [tagInput, setTagInput] = useState("");

  useEffect(() => {
    setDraft(config ? structuredClone(config) : null);
    setNCtxInput(config ? String(config.runtime.n_ctx) : "");
    setStripParamsDraft(config?.runtime.strip_params.join(", ") ?? "");
    setExtraArgsDraft(config?.runtime.extra_args.join(" ") ?? "");
  }, [config]);

  // Fetch per-engine compatibility badges for the config's artifact
  useEffect(() => {
    if (!draft?.artifact_id || engines.length === 0) {
      setCompatMap({});
      return;
    }
    let cancelled = false;
    api
      .checkEngineCompatibility({ artifact_id: draft.artifact_id })
      .then((res) => {
        if (cancelled) return;
        const map: Record<string, CompatibilityResult> = {};
        for (const r of res.results ?? []) {
          map[r.engine_id] = r;
        }
        setCompatMap(map);
      })
      .catch(() => {
        if (!cancelled) setCompatMap({});
      });
    return () => {
      cancelled = true;
    };
  }, [draft?.artifact_id, engines.length]);

  // Fetch engine+artifact-filtered compatible LoRAs
  useEffect(() => {
    if (!draft?.artifact_id || !draft?.engine_component) {
      setCompatibleLoras(null);
      return;
    }
    let cancelled = false;
    api
      .getCompatibleLoras(draft.artifact_id, draft.engine_component)
      .then((res) => {
        if (!cancelled) setCompatibleLoras(res.loras ?? []);
      })
      .catch(() => {
        if (!cancelled) setCompatibleLoras(null);
      });
    return () => {
      cancelled = true;
    };
  }, [draft?.artifact_id, draft?.engine_component, loras.length]);

  const gpus = hardware?.gpus ?? [];
  const poolVramMib =
    draft?.placement.gpus.reduce((acc, b) => {
      const g = gpus.find((x) => x.pool === b.pool || x.gpu_uuid === b.gpu_uuid);
      return acc + (g?.vram_usable_mib ?? 24576);
    }, 0) ||
    gpus[0]?.vram_usable_mib ||
    24576;
  const targetRamMib = hardware?.host_memory.ram_usable_mib ?? 65536;

  // Live Memory Simulation (hits /api/v1/memory/simulate, falls back cleanly to client estimator)
  const selectedEngine = engines.find((e) => e.id === draft?.engine_component);
  const kvOptions = kvOptionsForEngine(selectedEngine);
  useEffect(() => {
    if (!draft) return;
    const localEst = estimateClientMemory(artifact, draft, poolVramMib, targetRamMib, selectedEngine);
    setSim(localEst);
    if (!artifact) return;

    let cancelled = false;
    const timer = window.setTimeout(() => {
      api
        .simulateMemory({
          artifact_id: draft.artifact_id,
          gpu_pools: draft.placement.gpus.map((g) => g.pool),
          n_ctx: draft.runtime.n_ctx,
          parallel: draft.runtime.parallel,
          kv_quant_k: draft.runtime.kv_quant.k,
          kv_quant_v: draft.runtime.kv_quant.v,
          offload_strategy: draft.placement.offload_strategy,
          engine_component: draft.engine_component,
        })
        .then((res) => {
          if (!cancelled) setSim(res);
        })
        .catch(() => {
          // keep local analytical estimate
        });
    }, 150);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    draft?.artifact_id,
    draft?.engine_component,
    draft?.runtime.n_ctx,
    draft?.runtime.parallel,
    draft?.runtime.kv_quant.k,
    draft?.runtime.kv_quant.v,
    draft?.placement.offload_strategy,
    draft?.placement.gpus.map((g) => g.pool).join(","),
    artifact,
    selectedEngine,
    poolVramMib,
    targetRamMib,
  ]);

  if (!config || !draft) return null;

  const apiRoles = roles?.roles ?? [];
  const pinnedRoles = apiRoles.filter((r) => r.config_id === draft.config_id);
  const pinnedRoleIds = new Set(pinnedRoles.map((r) => r.id.toLowerCase()));
  const roleTagIds = apiRoles.map((r) => r.id);
  const roleTagSet = new Set(roleTagIds.map((t) => t.toLowerCase()));
  const customTags = [...new Set(allConfigs.flatMap((c) => c.tags ?? []))]
    .filter((t) => !roleTagSet.has(t.toLowerCase()))
    .sort();
  const suggestedTags = [...roleTagIds, ...customTags];
  const memorySim = sim ?? estimateClientMemory(artifact, draft, poolVramMib, targetRamMib, selectedEngine);
  const isPresetCtx = (CONTEXT_PRESETS as readonly number[]).includes(draft.runtime.n_ctx);

  const updateSampler = <K extends keyof RunConfig["sampler"]>(
    key: K,
    val: RunConfig["sampler"][K],
  ) => {
    setDraft((prev) => (prev ? { ...prev, sampler: { ...prev.sampler, [key]: val } } : prev));
  };

  const toggleGpuPool = (pool: string) => {
    const gpu = gpus.find((g) => g.pool === pool);
    if (!gpu) return;
    setDraft((prev) => {
      if (!prev) return prev;
      const exists = prev.placement.gpus.some((b) => b.pool === pool);
      const next = exists
        ? prev.placement.gpus.filter((b) => b.pool !== pool)
        : [
            ...prev.placement.gpus,
            { pool: gpu.pool, pci_bus_id: gpu.pci_bus_id, gpu_uuid: gpu.gpu_uuid },
          ];
      return {
        ...prev,
        placement: {
          ...prev.placement,
          gpus: next.length > 0 ? next : prev.placement.gpus,
        },
      };
    });
  };

  const toggleLora = (loraId: string) => {
    setDraft((prev) => {
      if (!prev) return prev;
      const exists = prev.runtime.loaded_loras.some((l) => l.lora_id === loraId);
      const next = exists
        ? prev.runtime.loaded_loras.filter((l) => l.lora_id !== loraId)
        : [
            ...prev.runtime.loaded_loras,
            { id: prev.runtime.loaded_loras.length, lora_id: loraId, default_scale: 1.0 },
          ];
      return { ...prev, runtime: { ...prev.runtime, loaded_loras: next } };
    });
  };

  const parseStripParams = (raw: string): string[] =>
    raw
      .split(",")
      .map((x) => x.trim())
      .filter(Boolean);

  const parseExtraArgs = (raw: string): string[] =>
    raw.trim() ? raw.trim().split(/\s+/) : [];

  const commitTagInput = (current: RunConfig, raw: string): { draft: RunConfig; committed: boolean } => {
    const tag = raw.trim();
    if (!tag || (current.tags ?? []).includes(tag)) return { draft: current, committed: Boolean(tag) };
    return { draft: { ...current, tags: [...(current.tags ?? []), tag] }, committed: true };
  };

  const commitContextInput = (raw: string) => {
    const parsed = parseContextInput(raw);
    if (parsed !== null) {
      const clamped = Math.max(256, parsed);
      setDraft((prev) =>
        prev ? { ...prev, runtime: { ...prev.runtime, n_ctx: clamped } } : prev,
      );
      setNCtxInput(String(clamped));
    } else {
      setNCtxInput(String(draft.runtime.n_ctx));
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const pendingTag = tagInput.trim();
      const finalTags =
        pendingTag && !(draft.tags ?? []).includes(pendingTag)
          ? [...(draft.tags ?? []), pendingTag]
          : [...(draft.tags ?? [])];
      if (pendingTag) setTagInput("");
      const parsedCtx = parseContextInput(nCtxInput);
      const finalCtx = parsedCtx !== null ? Math.max(256, parsedCtx) : draft.runtime.n_ctx;
      setNCtxInput(String(finalCtx));
      const nextDraft: RunConfig = {
        ...draft,
        tags: finalTags,
        runtime: {
          ...draft.runtime,
          n_ctx: finalCtx,
          strip_params: parseStripParams(stripParamsDraft),
          extra_args: parseExtraArgs(extraArgsDraft),
        },
      };
      setDraft(nextDraft);
      await onSaveConfig(nextDraft);
      onToast(`Saved ${nextDraft.display_name || nextDraft.config_id}`);
    } catch (err) {
      onToast(`Save failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Modify Config: ${draft.display_name || draft.config_id}`}
      className="fixed inset-0 z-50 flex justify-end"
      style={{ backgroundColor: "rgba(0,0,0,0.45)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-xl h-full overflow-hidden border-l ch-divider flex flex-col"
        style={{ backgroundColor: "var(--ch-bg)" }}
      >
        {/* Header */}
        <div className="shrink-0 p-5 border-b ch-divider flex items-start justify-between gap-3">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-base font-semibold truncate">
                {draft.display_name || draft.config_id}
              </h2>
              {pinnedRoles.map((pr) => {
                const roleCol = resolveRoleColor(pr.color);
                return (
                  <span
                    key={pr.id}
                    className="inline-flex items-center px-1.5 py-0.5 rounded-[4px] text-[11px] font-medium border"
                    style={{
                      backgroundColor: `color-mix(in srgb, ${roleCol} 16%, transparent)`,
                      borderColor: `color-mix(in srgb, ${roleCol} 36%, transparent)`,
                      color: roleCol,
                    }}
                  >
                    {pr.label}
                  </span>
                );
              })}
              {(draft.tags ?? [])
                .filter((t) => !pinnedRoleIds.has(t.toLowerCase()))
                .map((tag) => {
                  const matched = findRoleByTag(apiRoles, tag);
                  const matchedCol = matched ? resolveRoleColor(matched.color) : null;
                  return (
                    <span
                      key={tag}
                      className="px-1.5 py-0.5 rounded-[4px] text-[11px] font-mono border"
                      style={
                        matchedCol
                          ? {
                              borderColor: `color-mix(in srgb, ${matchedCol} 45%, transparent)`,
                              backgroundColor: `color-mix(in srgb, ${matchedCol} 7%, transparent)`,
                              color: matchedCol,
                            }
                          : {
                              borderColor: "var(--ch-border)",
                              color: "var(--ch-muted)",
                            }
                      }
                    >
                      {tag}
                    </span>
                  );
                })}
            </div>
            <div className="flex items-center gap-2 flex-wrap text-xs text-[var(--ch-muted)]">
              <span className="font-mono">{draft.config_id}</span>
              {artifact && (
                <span>
                  · {artifact.quant ?? artifact.quant_scheme ?? artifact.format.toUpperCase()} (
                  {fmtGiB(artifact.size_bytes / (1024 * 1024))} GB)
                </span>
              )}
              {family && (
                <button
                  type="button"
                  onClick={() => onOpenVariant(family.family_id, draft.artifact_id)}
                  className="underline"
                  style={{ color: "var(--ch-accent)" }}
                >
                  Open Variant →
                </button>
              )}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close config editor"
            className="p-1.5 rounded-lg ch-btn"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Single Consolidated Body */}
        <div className="p-5 space-y-4 flex-1 overflow-y-auto text-xs">
          {/* Live Segmented Memory Budget Simulator */}
          <div className="ch-card rounded-xl p-4">
            <MemoryBar
              sim={memorySim}
              poolLabel={draft.placement.gpus.map((g) => g.pool).join("+") || "gpu0"}
            />
          </div>

          {/* Section 1: Run Settings */}
          <div className="ch-card rounded-xl p-4 space-y-3.5">
            <div className="font-semibold text-sm">Run Settings</div>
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

            {/* GPU Placement */}
            {gpus.length > 0 && (
              <div className="space-y-1.5 pt-2 border-t ch-divider">
                <div className="text-[var(--ch-muted)]">Target GPUs</div>
                <div className="flex flex-wrap gap-2">
                  {gpus.map((g) => {
                    const active = draft.placement.gpus.some((b) => b.pool === g.pool);
                    return (
                      <button
                        key={g.gpu_uuid}
                        type="button"
                        onClick={() => toggleGpuPool(g.pool)}
                        className={`px-2.5 py-1 rounded-lg border font-mono ${
                          active ? "ch-btn-primary" : "ch-btn"
                        }`}
                      >
                        {g.pool} · {g.name}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Template & Sandbox */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t ch-divider">
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Chat Template Override</span>
                <select
                  value={draft.runtime.chat_template_id ?? ""}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      runtime: {
                        ...draft.runtime,
                        chat_template_id: e.target.value || null,
                      },
                    })
                  }
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                >
                  <option value="">Model Default / Native</option>
                  {templates.map((t) => (
                    <option key={t.template_id} value={t.template_id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Sandbox Profile</span>
                <select
                  value={draft.sandbox_profile}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      sandbox_profile: e.target.value as RunConfig["sandbox_profile"],
                    })
                  }
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                >
                  <option value="direct">Direct (systemd / Job Object)</option>
                  <option value="linux_bwrap_offline">Linux bwrap (--unshare-net)</option>
                </select>
              </label>
            </div>

            {/* Vision / mmproj Multimodal Control */}
            <div className="pt-2 border-t ch-divider space-y-2">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.runtime.enable_vision}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      runtime: { ...draft.runtime, enable_vision: e.target.checked },
                    })
                  }
                  style={{ accentColor: "var(--ch-accent)" }}
                />
                <span>
                  Enable Vision / Multimodal (mmproj)
                  {!draft.runtime.mmproj_path &&
                    !family?.default_mmproj_path &&
                    !(family?.companions ?? []).some(
                      (c) => c.kind === "mmproj" || c.kind === "vision" || c.kind === "media",
                    ) && (
                      <span className="ml-1.5 text-[11px] text-[var(--ch-muted)]">
                        (no mmproj attached)
                      </span>
                    )}
                </span>
              </label>
              {draft.runtime.enable_vision && (
                <label className="block space-y-1">
                  <span className="text-[var(--ch-muted)]">mmproj / Vision File Override</span>
                  <select
                    value={draft.runtime.mmproj_path ?? ""}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        runtime: { ...draft.runtime, mmproj_path: e.target.value || null },
                      })
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                  >
                    <option value="">
                      Model Family / Variant Default
                      {family?.default_mmproj_path
                        ? ` (${family.default_mmproj_path.split("/").pop()})`
                        : ""}
                    </option>
                    {(family?.companions ?? [])
                      .filter(
                        (c) => c.kind === "mmproj" || c.kind === "vision" || c.kind === "media",
                      )
                      .map((c) => (
                        <option key={c.asset_id} value={c.path}>
                          {c.name} ({c.kind})
                        </option>
                      ))}
                  </select>
                </label>
              )}
            </div>

            {/* Speculative / DFlash Drafter Control */}
            <div className="pt-2 border-t ch-divider space-y-2">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(draft.runtime.enable_drafter)}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      runtime: {
                        ...draft.runtime,
                        enable_drafter: e.target.checked,
                      },
                    })
                  }
                  style={{ accentColor: "var(--ch-accent)" }}
                />
                <span>Enable Speculative / DFlash Drafter</span>
              </label>
              {draft.runtime.enable_drafter && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <label className="block space-y-1 sm:col-span-2">
                    <span className="text-[var(--ch-muted)]">Drafter Model Path</span>
                    <input
                      type="text"
                      value={draft.runtime.drafter_path ?? ""}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          runtime: { ...draft.runtime, drafter_path: e.target.value || null },
                        })
                      }
                      placeholder={artifact?.drafter_path || "/path/to/dflash-draft-model.gguf"}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                    {(family?.companions ?? []).some((c) => c.kind === "drafter") && (
                      <div className="flex flex-wrap gap-1 pt-1">
                        {(family?.companions ?? [])
                          .filter((c) => c.kind === "drafter")
                          .map((c) => (
                            <button
                              key={c.asset_id}
                              type="button"
                              onClick={() =>
                                setDraft({
                                  ...draft,
                                  runtime: {
                                    ...draft.runtime,
                                    enable_drafter: true,
                                    drafter_path: c.path,
                                  },
                                })
                              }
                              className={`px-2 py-0.5 rounded text-[11px] font-mono ${
                                draft.runtime.drafter_path === c.path
                                  ? "ch-btn-primary"
                                  : "ch-btn"
                              }`}
                            >
                              {c.name}
                            </button>
                          ))}
                      </div>
                    )}
                  </label>
                  <label className="block space-y-1 sm:col-span-2">
                    <span className="text-[var(--ch-muted)]">
                      Speculation Mode (<code>spec_type</code>)
                    </span>
                    <select
                      value={String(draft.runtime.engine_config_overrides?.spec_type ?? "")}
                      onChange={(e) => {
                        const nextOverrides = { ...draft.runtime.engine_config_overrides };
                        if (!e.target.value) delete nextOverrides.spec_type;
                        else nextOverrides.spec_type = e.target.value;
                        setDraft({
                          ...draft,
                          runtime: {
                            ...draft.runtime,
                            engine_config_overrides: nextOverrides,
                          },
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    >
                      <option value="">default (auto)</option>
                      <option value="draft-dflash">draft-dflash (DFlash)</option>
                      <option value="draft-dspark">draft-dspark (DSpark)</option>
                      <option value="draft-simple">draft-simple</option>
                      <option value="draft-mtp">draft-mtp</option>
                      <option value="draft-mtp-adaptive">draft-mtp-adaptive</option>
                      <option value="draft-eagle3">draft-eagle3</option>
                    </select>
                  </label>
                </div>
              )}
            </div>

            {(loras.length > 0 || draft.runtime.loaded_loras.length > 0) &&
              (() => {
                const loraCap = selectedEngine?.lora_capability ?? "unknown";
                const eligible = compatibleLoras !== null ? compatibleLoras : loras;
                const eligibleIds = new Set(eligible.map((l) => l.lora_id));
                const attachedIncompatible = draft.runtime.loaded_loras.filter(
                  (x) => !eligibleIds.has(x.lora_id),
                );
                return (
                  <div className="space-y-1.5 pt-2 border-t ch-divider">
                    <div className="flex items-center justify-between gap-2 text-[var(--ch-muted)]">
                      <span>Attached LoRAs</span>
                      {loraCap === "none" ? (
                        <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">
                          Engine does not support LoRA
                        </span>
                      ) : compatibleLoras !== null ? (
                        <span className="text-[10px]">
                          {eligible.length} of {loras.length} compatible
                        </span>
                      ) : null}
                    </div>
                    {eligible.length === 0 && attachedIncompatible.length === 0 ? (
                      <div className="text-[11px] text-[var(--ch-muted)]">
                        {loraCap === "none"
                          ? `${draft.engine_component} does not support LoRA adapters.`
                          : "No compatible LoRAs match this model architecture and engine."}
                      </div>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {eligible.map((l) => {
                          const attached = draft.runtime.loaded_loras.some(
                            (x) => x.lora_id === l.lora_id,
                          );
                          return (
                            <button
                              key={l.lora_id}
                              type="button"
                              onClick={() => toggleLora(l.lora_id)}
                              className={`px-2.5 py-1 rounded-lg font-mono ${
                                attached ? "ch-btn-primary" : "ch-btn"
                              }`}
                            >
                              {l.name}
                            </button>
                          );
                        })}
                        {attachedIncompatible.map((x) => {
                          const rec = loras.find((l) => l.lora_id === x.lora_id);
                          return (
                            <button
                              key={x.lora_id}
                              type="button"
                              onClick={() => toggleLora(x.lora_id)}
                              title="Incompatible with selected engine or model — click to detach"
                              className="px-2.5 py-1 rounded-lg font-mono ch-pill-err"
                            >
                              {rec?.name ?? x.lora_id} (incompatible · detach)
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })()}

            <div className="pt-2 border-t ch-divider space-y-2">
              <div className="text-[var(--ch-muted)]">API Roles using this Config</div>
              {apiRoles.length === 0 && (
                <div className="text-[var(--ch-muted)]">No API Roles defined yet.</div>
              )}
              {apiRoles.map((r) => {
                const pinned = r.config_id === draft.config_id;
                const roleCol = resolveRoleColor(r.color);
                return (
                  <div key={r.id} className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="w-1 h-4 rounded-full shrink-0"
                        style={{ backgroundColor: roleCol }}
                      />
                      <span>{r.label}</span>
                      <code className="text-[var(--ch-muted)]">{r.id}</code>
                    </span>
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          await (pinned && onUnpinRole
                            ? onUnpinRole(r.id)
                            : onPinToRole(r.id, draft.config_id));
                        } catch (err) {
                          onToast(
                            `${pinned ? "Unpin" : "Pin"} failed: ${err instanceof Error ? err.message : String(err)}`,
                          );
                        }
                      }}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ${
                        pinned ? "ch-pill-ok font-semibold" : "ch-btn"
                      }`}
                    >
                      {pinned && <Check className="w-3.5 h-3.5" />}
                      {pinned ? "Pinned" : "Pin"}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Section 2: Full Sampler & Output Settings */}
          <div className="ch-card rounded-xl p-4 space-y-3.5">
            <div className="font-semibold text-sm">Sampler &amp; Output Settings</div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono">
              {(
                [
                  ["temperature", "Temperature", 0.05, 0, 5],
                  ["top_p", "Top P", 0.01, 0, 1],
                  ["top_k", "Top K", 1, 0, 500],
                  ["min_p", "Min P", 0.01, 0, 1],
                  ["repeat_penalty", "Repeat Penalty", 0.05, 0, 3],
                  ["presence_penalty", "Presence Pen.", 0.05, -2, 2],
                  ["frequency_penalty", "Frequency Pen.", 0.05, -2, 2],
                  ["seed", "Seed", 1, -1, 2147483647],
                ] as const
              ).map(([key, label, step, min, max]) => (
                <label key={key} className="space-y-1 font-sans">
                  <span className="text-[var(--ch-muted)]">{label}</span>
                  <input
                    type="number"
                    step={step}
                    min={min}
                    max={max}
                    placeholder="default"
                    value={draft.sampler[key] ?? ""}
                    onChange={(e) =>
                      updateSampler(key, e.target.value === "" ? null : Number(e.target.value))
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                  />
                </label>
              ))}
            </div>

            <div className="grid grid-cols-1 gap-3 pt-2 border-t ch-divider">
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">
                  Strip Client Params (comma-separated, e.g. <code>top_p, temperature</code>)
                </span>
                <input
                  type="text"
                  value={stripParamsDraft}
                  onChange={(e) => setStripParamsDraft(e.target.value)}
                  onBlur={() =>
                    setDraft((prev) =>
                      prev
                        ? {
                            ...prev,
                            runtime: {
                              ...prev.runtime,
                              strip_params: parseStripParams(stripParamsDraft),
                            },
                          }
                        : prev,
                    )
                  }
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Extra Engine CLI Args</span>
                <input
                  type="text"
                  value={extraArgsDraft}
                  onChange={(e) => setExtraArgsDraft(e.target.value)}
                  onBlur={() =>
                    setDraft((prev) =>
                      prev
                        ? {
                            ...prev,
                            runtime: {
                              ...prev.runtime,
                              extra_args: parseExtraArgs(extraArgsDraft),
                            },
                          }
                        : prev,
                    )
                  }
                  placeholder="--flash-attn on --cache-ram 8192"
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              </label>
            </div>

            {(selectedEngine?.tuning_knobs ?? []).filter(
              (k) => k.name !== "kv_quant" && k.override_key !== "kv_quant",
            ).length > 0 && (
              <div className="space-y-2 pt-3 border-t ch-divider">
                <div className="font-semibold text-[var(--ch-fg)]">
                  Engine Tuning Knobs ({selectedEngine?.id})
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {(selectedEngine?.tuning_knobs ?? [])
                    .filter((k) => k.name !== "kv_quant" && k.override_key !== "kv_quant")
                    .map((knob) => {
                      const overrideKey = knob.override_key || knob.name;
                      const currentVal = draft.runtime.engine_config_overrides[overrideKey];
                      const setOverride = (val: unknown) => {
                        setDraft((prev) => {
                          if (!prev) return prev;
                          const nextOverrides = { ...prev.runtime.engine_config_overrides };
                          if (val === undefined || val === "") {
                            delete nextOverrides[overrideKey];
                          } else {
                            nextOverrides[overrideKey] = val;
                          }
                          return {
                            ...prev,
                            runtime: {
                              ...prev.runtime,
                              engine_config_overrides: nextOverrides,
                            },
                          };
                        });
                      };
                      const values = Array.isArray(knob.values) ? knob.values : [];
                      const isBool =
                        values.length > 0 && values.every((v) => typeof v === "boolean");
                      return (
                        <label key={knob.name} className="space-y-1">
                          <span className="text-[var(--ch-muted)] flex items-center justify-between">
                            <span className="font-mono">{knob.name}</span>
                            {knob.tier && (
                              <span className="text-[10px] uppercase">{knob.tier}</span>
                            )}
                          </span>
                          {isBool ? (
                            <select
                              value={
                                currentVal === true
                                  ? "true"
                                  : currentVal === false
                                    ? "false"
                                    : ""
                              }
                              onChange={(e) =>
                                setOverride(
                                  e.target.value === ""
                                    ? undefined
                                    : e.target.value === "true",
                                )
                              }
                              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                            >
                              <option value="">default ({String(knob.default ?? "auto")})</option>
                              <option value="true">true</option>
                              <option value="false">false</option>
                            </select>
                          ) : values.length > 0 ? (
                            <select
                              value={currentVal !== undefined ? String(currentVal) : ""}
                              onChange={(e) => {
                                if (e.target.value === "") {
                                  setOverride(undefined);
                                  return;
                                }
                                const matched = values.find((v) => String(v) === e.target.value);
                                setOverride(matched !== undefined ? matched : e.target.value);
                              }}
                              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                            >
                              <option value="">default ({String(knob.default ?? "auto")})</option>
                              {values.map((v) => (
                                <option key={String(v)} value={String(v)}>
                                  {String(v)}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              type="text"
                              placeholder={
                                knob.default !== undefined ? String(knob.default) : "default"
                              }
                              value={currentVal !== undefined ? String(currentVal) : ""}
                              onChange={(e) => setOverride(e.target.value)}
                              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                            />
                          )}
                        </label>
                      );
                    })}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div
          className="shrink-0 p-4 border-t ch-divider flex items-center justify-between gap-2 text-xs"
          style={{ backgroundColor: "var(--ch-sidebar)" }}
        >
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onDuplicateConfig(draft)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Copy className="w-3.5 h-3.5" />
              Duplicate
            </button>
            <button
              type="button"
              onClick={() => onDeleteConfig(draft.config_id)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg ch-btn text-[var(--ch-err)]"
              title="Delete Config"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={saving}
              onClick={handleSave}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg font-semibold ch-btn-primary"
            >
              <Save className="w-3.5 h-3.5" />
              {saving ? "Saving..." : "Save Changes"}
            </button>
            <button
              type="button"
              onClick={() => onToggleLaunch(draft, isLoaded)}
              className={`inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg font-semibold cursor-pointer ${
                isLoaded ? "ch-btn-running" : "ch-btn-launch"
              }`}
            >
              {isLoaded ? (
                <>
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Stop
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  Launch
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
