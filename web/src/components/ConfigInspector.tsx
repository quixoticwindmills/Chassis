import { useEffect, useState } from "react";
import { Copy, Play, Save, Square, Trash2, X } from "lucide-react";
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
  fmtGiB,
  kvOptionsForEngine,
  resolveRoleColor,
} from "../utils/format";
import { MemoryBar } from "./MemoryBar";
import {
  GeneralAndPowerSection,
  parseContextInput,
} from "./inspector/GeneralAndPowerSection";
import { HardwareAndRuntimeSection } from "./inspector/HardwareAndRuntimeSection";
import { SamplerSettingsSection } from "./inspector/SamplerSettingsSection";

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
            <GeneralAndPowerSection
              draft={draft}
              setDraft={setDraft}
              engines={engines}
              compatMap={compatMap}
              selectedEngine={selectedEngine}
              kvOptions={kvOptions}
              gpus={gpus}
              settings={settings}
              apiRoles={apiRoles}
              suggestedTags={suggestedTags}
              nCtxInput={nCtxInput}
              setNCtxInput={setNCtxInput}
              tagInput={tagInput}
              setTagInput={setTagInput}
              commitTagInput={commitTagInput}
              commitContextInput={commitContextInput}
            />
            <HardwareAndRuntimeSection
              draft={draft}
              setDraft={setDraft}
              gpus={gpus}
              templates={templates}
              loras={loras}
              compatibleLoras={compatibleLoras}
              selectedEngine={selectedEngine}
              artifact={artifact}
              family={family}
              roles={roles}
              toggleGpuPool={toggleGpuPool}
              toggleLora={toggleLora}
              onPinToRole={onPinToRole}
              onUnpinRole={onUnpinRole}
              onToast={onToast}
            />
          </div>

          {/* Section 2: Full Sampler & Output Settings */}
          <div className="ch-card rounded-xl p-4 space-y-3.5">
            <div className="font-semibold text-sm">Sampler &amp; Output Settings</div>
            <SamplerSettingsSection
              draft={draft}
              setDraft={setDraft}
              selectedEngine={selectedEngine}
              stripParamsDraft={stripParamsDraft}
              setStripParamsDraft={setStripParamsDraft}
              extraArgsDraft={extraArgsDraft}
              setExtraArgsDraft={setExtraArgsDraft}
              parseStripParams={parseStripParams}
              parseExtraArgs={parseExtraArgs}
            />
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
