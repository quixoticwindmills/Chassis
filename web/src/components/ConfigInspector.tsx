import { useEffect, useState } from "react";
import { Copy, Download, Pin, Play, Save, Square, Trash2, X } from "lucide-react";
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
  dedupeTags,
  estimateClientMemory,
  findRoleByTag,
  fmtGiB,
  kvOptionsForEngine,
  resolveRoleColor,
} from "../utils/format";
import { MemoryBar } from "./MemoryBar";
import { CompanionFilesSection } from "./inspector/CompanionFilesSection";
import { EngineAndComputeSection, parseContextInput } from "./inspector/EngineAndComputeSection";
import { IdentityAndRoutingSection } from "./inspector/IdentityAndRoutingSection";
import { SamplerSettingsSection } from "./inspector/SamplerSettingsSection";
import { SectionCard } from "./inspector/SectionCard";
import { SystemAndSchedulingSection } from "./inspector/SystemAndSchedulingSection";

export interface ConfigInspectorProps {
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
  const [exporting, setExporting] = useState(false);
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
        for (const result of res.results ?? []) map[result.engine_id] = result;
        setCompatMap(map);
      })
      .catch(() => {
        if (!cancelled) setCompatMap({});
      });
    return () => {
      cancelled = true;
    };
  }, [draft?.artifact_id, engines.length]);

  useEffect(() => {
    if (!draft?.artifact_id || !draft.engine_component) {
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
    draft?.placement.gpus.reduce((total, binding) => {
      const gpu = gpus.find((item) => item.pool === binding.pool || item.gpu_uuid === binding.gpu_uuid);
      return total + (gpu?.vram_usable_mib ?? 24576);
    }, 0) ||
    gpus[0]?.vram_usable_mib ||
    24576;
  const targetRamMib = hardware?.host_memory.ram_usable_mib ?? 65536;
  const selectedEngine = engines.find((engine) => engine.id === draft?.engine_component);
  const kvOptions = kvOptionsForEngine(selectedEngine);

  useEffect(() => {
    if (!draft) return;
    const localEstimate = estimateClientMemory(artifact, draft, poolVramMib, targetRamMib, selectedEngine);
    setSim(localEstimate);
    if (!artifact) return;

    let cancelled = false;
    const timer = window.setTimeout(() => {
      api
        .simulateMemory({
          artifact_id: draft.artifact_id,
          gpu_pools: draft.placement.gpus.map((binding) => binding.pool),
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
        .catch(() => undefined);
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
    draft?.placement.gpus.map((binding) => binding.pool).join(","),
    artifact,
    selectedEngine,
    poolVramMib,
    targetRamMib,
  ]);

  if (!config || !draft) return null;

  const apiRoles = roles?.roles ?? [];
  const pinnedRoles = apiRoles.filter((role) => role.config_id === draft.config_id);
  const roleTagIds = apiRoles.map((role) => role.id);
  const roleTagSet = new Set(roleTagIds.map((tag) => tag.toLowerCase()));
  const customTags = dedupeTags(allConfigs.flatMap((item) => item.tags ?? []))
    .filter((tag) => !roleTagSet.has(tag.toLowerCase()))
    .sort((a, b) => a.localeCompare(b));
  const suggestedTags = [...roleTagIds, ...customTags];
  const memorySim =
    sim ?? estimateClientMemory(artifact, draft, poolVramMib, targetRamMib, selectedEngine);

  const toggleGpuPool = (pool: string) => {
    const gpu = gpus.find((item) => item.pool === pool);
    if (!gpu) return;
    setDraft((previous) => {
      if (!previous) return previous;
      const exists = previous.placement.gpus.some((binding) => binding.pool === pool);
      const next = exists
        ? previous.placement.gpus.filter((binding) => binding.pool !== pool)
        : [
            ...previous.placement.gpus,
            { pool: gpu.pool, pci_bus_id: gpu.pci_bus_id, gpu_uuid: gpu.gpu_uuid },
          ];
      return {
        ...previous,
        placement: {
          ...previous.placement,
          gpus: next.length > 0 ? next : previous.placement.gpus,
        },
      };
    });
  };

  const toggleLora = (loraId: string) => {
    setDraft((previous) => {
      if (!previous) return previous;
      const exists = previous.runtime.loaded_loras.some((lora) => lora.lora_id === loraId);
      const next = exists
        ? previous.runtime.loaded_loras.filter((lora) => lora.lora_id !== loraId)
        : [
            ...previous.runtime.loaded_loras,
            { id: previous.runtime.loaded_loras.length, lora_id: loraId, default_scale: 1.0 },
          ];
      return { ...previous, runtime: { ...previous.runtime, loaded_loras: next } };
    });
  };

  const parseStripParams = (raw: string): string[] =>
    raw.split(",").map((value) => value.trim()).filter(Boolean);

  const parseExtraArgs = (raw: string): string[] =>
    raw.trim() ? raw.trim().split(/\s+/) : [];

  const commitContextInput = (raw: string) => {
    const parsed = parseContextInput(raw);
    if (parsed !== null) {
      const clamped = Math.max(256, parsed);
      setDraft((previous) =>
        previous ? { ...previous, runtime: { ...previous.runtime, n_ctx: clamped } } : previous,
      );
      setNCtxInput(String(clamped));
    } else {
      setNCtxInput(String(draft.runtime.n_ctx));
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const pendingParts = tagInput
        .split(/[,\s]+/)
        .map((part) => part.trim())
        .filter(Boolean);
      const finalTags = dedupeTags([...(draft.tags ?? []), ...pendingParts]);
      if (pendingParts.length > 0) setTagInput("");
      const parsedContext = parseContextInput(nCtxInput);
      const finalContext = parsedContext !== null ? Math.max(256, parsedContext) : draft.runtime.n_ctx;
      setNCtxInput(String(finalContext));
      const nextDraft: RunConfig = {
        ...draft,
        tags: finalTags,
        runtime: {
          ...draft.runtime,
          n_ctx: finalContext,
          strip_params: parseStripParams(stripParamsDraft),
          extra_args: parseExtraArgs(extraArgsDraft),
        },
      };
      setDraft(nextDraft);
      await onSaveConfig(nextDraft);
      onToast(`Saved ${nextDraft.display_name || nextDraft.config_id}`);
    } catch (error) {
      onToast(`Save failed: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setSaving(false);
    }
  };

  const isDirty =
    JSON.stringify(draft) !== JSON.stringify(config) ||
    stripParamsDraft !== (config.runtime.strip_params.join(", ")) ||
    extraArgsDraft !== (config.runtime.extra_args.join(" ")) ||
    nCtxInput !== String(config.runtime.n_ctx);

  const handleExport = async () => {
    setExporting(true);
    try {
      const yaml = await api.exportConfigYaml(draft.config_id);
      const blob = new Blob([yaml], { type: "application/x-yaml" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `${draft.config_id}.yaml`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
      onToast(
        isDirty
          ? `Exported saved ${draft.config_id}.yaml (unsaved edits not included)`
          : `Exported ${draft.config_id}.yaml`,
      );
    } catch (error) {
      onToast(`Export failed: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Modify Config: ${draft.display_name || draft.config_id}`}
      className="fixed inset-0 z-50 flex justify-end"
      style={{ backgroundColor: "rgba(0,0,0,0.45)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-xl h-full overflow-hidden border-l ch-divider flex flex-col"
        style={{ backgroundColor: "var(--ch-bg)" }}
      >
        <div className="shrink-0 p-5 border-b ch-divider flex items-start justify-between gap-3">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-base font-semibold truncate">
                {draft.display_name || draft.config_id}
              </h2>
              {(draft.tags ?? []).map((tag) => {
                const matched = findRoleByTag(apiRoles, tag);
                const color = matched ? resolveRoleColor(matched.color) : null;
                return (
                  <span
                    key={tag}
                    className="px-1.5 py-0.5 rounded-[4px] text-[11px] font-mono border"
                    style={
                      color
                        ? {
                            borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                            backgroundColor: `color-mix(in srgb, ${color} 7%, transparent)`,
                            color,
                          }
                        : { borderColor: "var(--ch-border)", color: "var(--ch-muted)" }
                    }
                  >
                    {tag}
                  </span>
                );
              })}
            </div>
            {pinnedRoles.length > 0 && (
              <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
                <span className="inline-flex items-center gap-1 text-[var(--ch-muted)]">
                  <Pin className="w-3 h-3" />
                  Pinned API Role{pinnedRoles.length > 1 ? "s" : ""}:
                </span>
                {pinnedRoles.map((role) => {
                  const color = resolveRoleColor(role.color);
                  return (
                    <span
                      key={role.id}
                      className="inline-flex items-center px-1.5 py-0.5 rounded-[4px] font-medium border"
                      style={{
                        backgroundColor: `color-mix(in srgb, ${color} 16%, transparent)`,
                        borderColor: `color-mix(in srgb, ${color} 36%, transparent)`,
                        color,
                      }}
                    >
                      {role.label}
                    </span>
                  );
                })}
              </div>
            )}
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

        <div className="p-5 space-y-4 flex-1 overflow-y-auto text-xs">
          <SectionCard title="Identity & Routing">
            <IdentityAndRoutingSection
              draft={draft}
              setDraft={setDraft}
              apiRoles={apiRoles}
              suggestedTags={suggestedTags}
              tagInput={tagInput}
              setTagInput={setTagInput}
              onPinToRole={onPinToRole}
              onUnpinRole={onUnpinRole}
              onToast={onToast}
            />
          </SectionCard>

          <SectionCard title="Engine & Compute">
            <EngineAndComputeSection
              draft={draft}
              setDraft={setDraft}
              engines={engines}
              compatMap={compatMap}
              selectedEngine={selectedEngine}
              kvOptions={kvOptions}
              gpus={gpus}
              artifact={artifact}
              nCtxInput={nCtxInput}
              setNCtxInput={setNCtxInput}
              commitContextInput={commitContextInput}
              toggleGpuPool={toggleGpuPool}
              memoryBar={
                <MemoryBar
                  sim={memorySim}
                  poolLabel={draft.placement.gpus.map((binding) => binding.pool).join("+") || "gpu0"}
                />
              }
            />
          </SectionCard>

          <SectionCard title="Companion Files">
            <CompanionFilesSection
              draft={draft}
              setDraft={setDraft}
              selectedEngine={selectedEngine}
              artifact={artifact}
              family={family}
              templates={templates}
              loras={loras}
              compatibleLoras={compatibleLoras}
              toggleLora={toggleLora}
            />
          </SectionCard>

          <SectionCard title="Sampler & Output">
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
          </SectionCard>

          <SectionCard title="System & Scheduling">
            <SystemAndSchedulingSection
              draft={draft}
              setDraft={setDraft}
              hardware={hardware}
              settings={settings}
            />
          </SectionCard>
        </div>

        <div
          className="shrink-0 p-4 border-t ch-divider flex items-center justify-between gap-2 text-xs"
          style={{ backgroundColor: "var(--ch-sidebar)" }}
        >
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={exporting}
              onClick={() => void handleExport()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              {exporting ? "Exporting..." : "Export"}
            </button>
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
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg font-semibold ch-btn-primary"
            >
              <Save className="w-3.5 h-3.5" />
              {saving ? "Saving..." : "Save Changes"}
            </button>
            <button
              type="button"
              onClick={() => onToggleLaunch(draft, isLoaded)}
              className={`inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg font-semibold cursor-pointer ${isLoaded ? "ch-btn-running" : "ch-btn-launch"}`}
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
