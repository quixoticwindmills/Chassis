import { useEffect, useState } from "react";
import { Check, Copy, Play, Save, Send, Square, Trash2, X } from "lucide-react";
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
} from "../utils/format";
import { MemoryBar } from "./MemoryBar";

interface ConfigInspectorProps {
  config: RunConfig | null;
  initialTab: "overview" | "modify" | "test" | "connect";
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
  initialTab,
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
  const [tab, setTab] = useState<"overview" | "modify" | "test" | "connect">(initialTab);
  const [draft, setDraft] = useState<RunConfig | null>(config);
  const [saving, setSaving] = useState(false);
  const [sim, setSim] = useState<MemorySimulation | null>(null);
  const [compatMap, setCompatMap] = useState<Record<string, CompatibilityResult>>({});
  const [compatibleLoras, setCompatibleLoras] = useState<LoraRecord[] | null>(null);
  const [stripParamsDraft, setStripParamsDraft] = useState<string>(
    config?.runtime.strip_params.join(", ") ?? "",
  );
  const [extraArgsDraft, setExtraArgsDraft] = useState<string>(
    config?.runtime.extra_args.join(" ") ?? "",
  );
  const [prompt, setPrompt] = useState("Return a JSON object with keys status and engine.");
  const [testOutput, setTestOutput] = useState<string>("");
  const [testing, setTesting] = useState(false);
  const [tagInput, setTagInput] = useState("");
  const [testTarget, setTestTarget] = useState<string>("");

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, config?.config_id]);

  useEffect(() => {
    setDraft(config ? structuredClone(config) : null);
    setStripParamsDraft(config?.runtime.strip_params.join(", ") ?? "");
    setExtraArgsDraft(config?.runtime.extra_args.join(" ") ?? "");
    setTestOutput("");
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
  const primaryRole = pinnedRoles[0] ?? null;
  const effectiveTarget = testTarget || primaryRole?.id || draft.config_id;
  const roleTagIds = apiRoles.map((r) => r.id);
  const roleTagSet = new Set(roleTagIds.map((t) => t.toLowerCase()));
  const customTags = [...new Set(allConfigs.flatMap((c) => c.tags ?? []))]
    .filter((t) => !roleTagSet.has(t.toLowerCase()))
    .sort();
  const suggestedTags = [...roleTagIds, ...customTags];
  const memorySim = sim ?? estimateClientMemory(artifact, draft, poolVramMib, targetRamMib, selectedEngine);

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

  const handleSave = async () => {
    setSaving(true);
    try {
      const pendingTag = tagInput.trim();
      const finalTags = pendingTag && !(draft.tags ?? []).includes(pendingTag) ? [...(draft.tags ?? []), pendingTag] : [...(draft.tags ?? [])];
      if (pendingTag) setTagInput("");
      const nextDraft: RunConfig = {
        ...draft,
        tags: finalTags,
        runtime: {
          ...draft.runtime,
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

  const handleQuickTest = async () => {
    setTesting(true);
    setTestOutput("");
    const modelName = effectiveTarget;
    try {
      const t0 = performance.now();
      const data = await api.chatTest({
        model: modelName,
        prompt,
        max_tokens: 128,
      });
      const elapsed = Math.round(performance.now() - t0);
      const text = data.choices?.[0]?.message?.content ?? JSON.stringify(data, null, 2);
      setTestOutput(`${text}\n\n— Completed in ${elapsed} ms via ${modelName} (daemon proxy)`);
    } catch (err) {
      setTestOutput(
        `Quick Test failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setTesting(false);
    }
  };

  const apiModelName = effectiveTarget;
  const routerBase = `http://${settings.router_host}:${settings.router_port}`;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Config Inspector: ${draft.display_name || draft.config_id}`}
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
              {pinnedRoles.map((pr) => (
                <span key={pr.id} className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium"
                  style={{ backgroundColor: `color-mix(in srgb, ${pr.color} 16%, transparent)`, color: pr.color }}>
                  <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: pr.color }} />
                  {pr.label}
                </span>
              ))}
              {(draft.tags ?? [])
                .filter((t) => !pinnedRoleIds.has(t.toLowerCase()))
                .map((tag) => {
                  const matched = findRoleByTag(apiRoles, tag);
                  return (
                    <span
                      key={tag}
                      className="px-1.5 py-0.5 rounded-md text-[11px] font-mono border"
                      style={
                        matched
                          ? {
                              borderColor: `color-mix(in srgb, ${matched.color} 45%, transparent)`,
                              backgroundColor: `color-mix(in srgb, ${matched.color} 7%, transparent)`,
                              color: matched.color,
                            }
                          : {
                              borderColor: "var(--ch-border)",
                              color: "var(--ch-muted)",
                            }
                      }
                    >
                      #{tag}
                    </span>
                  );
                })}
            </div>
            <div className="text-xs font-mono text-[var(--ch-muted)]">{draft.config_id}</div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close config inspector"
            className="p-1.5 rounded-lg ch-btn"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Inspector Sub-tabs */}
        <div className="shrink-0 px-5 pt-2 border-b ch-divider flex items-center gap-1 text-xs">
          {(
            [
              ["overview", "Overview"],
              ["modify", "Modify"],
              ["test", "Quick Test"],
              ["connect", "Connect"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`px-3 py-2 border-b-2 transition ${tab === id ? "font-semibold" : ""}`}
              style={{
                borderColor: tab === id ? "var(--ch-accent)" : "transparent",
                color: tab === id ? "var(--ch-fg)" : "var(--ch-muted)",
              }}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Body */}
        <div className="p-5 space-y-4 flex-1 overflow-y-auto text-xs">
          {tab === "overview" && (
            <>
              <div className="ch-card rounded-xl p-4">
                <MemoryBar
                  sim={memorySim}
                  poolLabel={draft.placement.gpus.map((g) => g.pool).join("+") || "gpu0"}
                />
              </div>

              <div className="grid grid-cols-2 gap-3 tnum">
                <div className="ch-card rounded-xl p-3.5">
                  <div className="text-[var(--ch-muted)]">Context &amp; Reasoning</div>
                  <div className="font-mono font-semibold text-sm mt-1">
                    {fmtCtx(draft.runtime.n_ctx)} · {draft.reasoning_mode || "off"}
                  </div>
                </div>
                <div className="ch-card rounded-xl p-3.5">
                  <div className="text-[var(--ch-muted)]">Engine &amp; Concurrency</div>
                  <div className="font-mono font-semibold text-sm mt-1 truncate">
                    {draft.engine_component} · np={draft.runtime.parallel}
                  </div>
                </div>
                <div className="ch-card rounded-xl p-3.5">
                  <div className="text-[var(--ch-muted)]">KV Cache &amp; Offload</div>
                  <div className="font-mono font-semibold text-sm mt-1">
                    {draft.runtime.kv_quant.k}/{draft.runtime.kv_quant.v} ·{" "}
                    {draft.placement.offload_strategy}
                  </div>
                </div>
                <div className="ch-card rounded-xl p-3.5">
                  <div className="text-[var(--ch-muted)]">Sampler Defaults</div>
                  <div className="font-mono font-semibold text-sm mt-1">
                    T={draft.sampler.temperature ?? "def"} · P={draft.sampler.top_p ?? "def"} · K=
                    {draft.sampler.top_k ?? "def"}
                  </div>
                </div>
              </div>

              <div className="ch-card rounded-xl p-4 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold">Model Variant</span>
                  {family && (
                    <button
                      type="button"
                      onClick={() => onOpenVariant(family.family_id, draft.artifact_id)}
                      className="underline"
                      style={{ color: "var(--ch-accent)" }}
                    >
                      Open Variant Details →
                    </button>
                  )}
                </div>
                <div className="text-[var(--ch-muted)]">
                  {family?.name ?? artifact?.name ?? draft.artifact_id} ·{" "}
                  {artifact
                    ? `${artifact.quant ?? artifact.quant_scheme ?? artifact.format.toUpperCase()}${artifact.quant_bits != null ? ` (${artifact.quant_bits}b)` : ""} (${fmtGiB(artifact.size_bytes / (1024 * 1024))} GB)`
                    : "—"}
                </div>
                <div className="text-[var(--ch-muted)]">
                  LoRAs:{" "}
                  {draft.runtime.loaded_loras.length
                    ? draft.runtime.loaded_loras.map((l) => `${l.lora_id} (${l.default_scale})`).join(", ")
                    : "None"}{" "}
                  · Sandbox: <code>{draft.sandbox_profile}</code>
                </div>
              </div>
            </>
          )}

          {tab === "modify" && (
            <>
              {/* Live Segmented Memory Budget Simulator */}
              <div className="ch-card rounded-xl p-4">
                <MemoryBar
                  sim={memorySim}
                  poolLabel={draft.placement.gpus.map((g) => g.pool).join("+") || "gpu0"}
                />
              </div>

              {/* Section 1: Run Settings (Context + Reasoning at the very top) */}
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
                            return <span className="px-1.5 py-0.5 rounded ch-pill-err text-[10px]">incompatible HW</span>;
                          }
                          return null;
                        }
                        const pill =
                          compat.status === "optimal" || compat.status === "compatible"
                            ? "ch-pill-ok"
                            : compat.status === "missing_prereqs"
                              ? "ch-pill-warn"
                              : "ch-pill-err";
                        return <span className={`px-1.5 py-0.5 rounded text-[10px] ${pill}`}>{compat.status}</span>;
                      })()}
                    </span>
                    <select
                      value={draft.engine_component}
                      onChange={(e) =>
                        setDraft({ ...draft, engine_component: e.target.value })
                      }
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
                  <label className="space-y-1">
                    <span className="text-[var(--ch-muted)]">Context (n_ctx)</span>
                    <select
                      value={draft.runtime.n_ctx}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          runtime: { ...draft.runtime, n_ctx: Number(e.target.value) },
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    >
                      {![4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144].includes(
                        draft.runtime.n_ctx,
                      ) && (
                        <option value={draft.runtime.n_ctx}>
                          {fmtCtx(draft.runtime.n_ctx)} ({draft.runtime.n_ctx}) · custom
                        </option>
                      )}
                      {[4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144].map((v) => (
                        <option key={v} value={v}>
                          {fmtCtx(v)} ({v})
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="space-y-1">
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
                    <span className="text-[var(--ch-muted)]">Tags (API Role tags &amp; custom tags)</span>
                    <div className="flex flex-wrap gap-1.5 items-center">
                      {(draft.tags ?? []).map((tag) => {
                        const matched = findRoleByTag(apiRoles, tag);
                        return (
                          <span
                            key={tag}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border"
                            style={
                              matched
                                ? {
                                    borderColor: `color-mix(in srgb, ${matched.color} 45%, transparent)`,
                                    backgroundColor: `color-mix(in srgb, ${matched.color} 8%, transparent)`,
                                    color: matched.color,
                                  }
                                : {
                                    borderColor: "var(--ch-border)",
                                    color: "var(--ch-muted)",
                                  }
                            }
                          >
                            #{tag}
                            <button type="button" aria-label={`Remove tag ${tag}`} onClick={() => setDraft({ ...draft, tags: draft.tags.filter((x) => x !== tag) })}>×</button>
                          </span>
                        );
                      })}
                      <input type="text" value={tagInput} placeholder="Type + Enter or comma"
                        onChange={(e) => {
                          const v = e.target.value;
                          if (v.endsWith(",") || v.endsWith(" ")) { const tag = v.replace(/[, ]+$/, "").trim(); if (tag && !(draft.tags ?? []).includes(tag)) setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] }); setTagInput(""); }
                          else setTagInput(v);
                        }}
                        onBlur={() => { if (tagInput.trim()) { setDraft((prev) => prev ? commitTagInput(prev, tagInput).draft : prev); setTagInput(""); } }}
                        onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); const tag = tagInput.trim(); if (tag && !(draft.tags ?? []).includes(tag)) setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] }); setTagInput(""); } }}
                        className="px-2 py-1 rounded-lg ch-btn min-w-32" />
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {suggestedTags
                        .filter((tag) => !(draft.tags ?? []).some((x) => x.toLowerCase() === tag.toLowerCase()))
                        .map((tag) => {
                          const matched = findRoleByTag(apiRoles, tag);
                          return (
                            <button
                              key={tag}
                              type="button"
                              onClick={() => setDraft({ ...draft, tags: [...(draft.tags ?? []), tag] })}
                              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border transition ch-btn-ghost"
                              style={
                                matched
                                  ? { borderColor: `color-mix(in srgb, ${matched.color} 32%, transparent)` }
                                  : { borderColor: "var(--ch-border)" }
                              }
                            >
                              {matched && <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ backgroundColor: matched.color }} />}
                              + #{tag}
                            </button>
                          );
                        })}
                    </div>
                  </div>
                  <label className="space-y-1 col-span-2 flex items-start gap-2">
                    <input type="checkbox" checked={draft.expose_in_api} onChange={(e) => setDraft({ ...draft, expose_in_api: e.target.checked })} className="mt-0.5" />
                    <span><span className="text-[var(--ch-fg)]">Expose directly in <code>/v1/models</code></span><br /><span className="text-[var(--ch-muted)]">API Roles are always listed. Raw Configs are unlisted by default and callable by ID.</span></span>
                  </label>
                  <label className="space-y-1">
                    <span className="text-[var(--ch-muted)]">Power Profile</span>
                    <select value={draft.power_profile ?? ""} onChange={(e) => setDraft({ ...draft, power_profile: e.target.value || null })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn">
                      <option value="">Use rig default</option>
                      {settings.power_profiles.map((pp) => (<option key={pp.id} value={pp.id}>{pp.label}</option>))}
                    </select>
                  </label>
                  {gpus.length > 0 && (
                    <div className="space-y-1.5 col-span-2">
                      <span className="text-[var(--ch-muted)]">Per-GPU Power Limits (W)</span>
                      <div className="grid grid-cols-2 gap-3">
                        {gpus.map((gpu) => (
                          <label key={gpu.pci_bus_id} className="space-y-1">
                            <span className="text-[var(--ch-muted)]">{gpu.pool} · {gpu.name}</span>
                            <input type="number" min={0} step={1} placeholder="Profile default" value={draft.power_limits_w?.[gpu.pci_bus_id] ?? ""} onChange={(e) => setDraft((prev) => { if (!prev) return prev; const next = { ...(prev.power_limits_w ?? {}) }; const v = Number(e.target.value); if (!e.target.value || v === 0) delete next[gpu.pci_bus_id]; else next[gpu.pci_bus_id] = v; return { ...prev, power_limits_w: next }; })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono" />
                          </label>
                        ))}
                      </div>
                      <p className="text-[var(--ch-muted)]">Custom limits override the selected power profile when power control is enabled. Leave empty or 0 to clear.</p>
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

                {/* Template & LoRAs */}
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
                          .filter((c) => c.kind === "mmproj" || c.kind === "vision" || c.kind === "media")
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
                          placeholder={
                            artifact?.drafter_path || "/path/to/dflash-draft-model.gguf"
                          }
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

                {(loras.length > 0 || draft.runtime.loaded_loras.length > 0) && (() => {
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
                  {apiRoles.length === 0 && <div className="text-[var(--ch-muted)]">No API Roles defined yet.</div>}
                  {apiRoles.map((r) => {
                    const pinned = r.config_id === draft.config_id;
                    return (
                      <div key={r.id} className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full" style={{ backgroundColor: r.color }} />{r.label} <code className="text-[var(--ch-muted)]">{r.id}</code></span>
                        <button type="button" onClick={async () => { try { await (pinned && onUnpinRole ? onUnpinRole(r.id) : onPinToRole(r.id, draft.config_id)); } catch (err) { onToast(`${pinned ? "Unpin" : "Pin"} failed: ${err instanceof Error ? err.message : String(err)}`); } }} className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ${pinned ? "ch-pill-ok font-semibold" : "ch-btn"}`}>{pinned && <Check className="w-3.5 h-3.5" />}{pinned ? "Pinned" : "Pin"}</button>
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
                          updateSampler(
                            key,
                            e.target.value === "" ? null : Number(e.target.value),
                          )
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
                                <option value="">
                                  default ({String(knob.default ?? "auto")})
                                </option>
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
                                  const matched = values.find(
                                    (v) => String(v) === e.target.value,
                                  );
                                  setOverride(matched !== undefined ? matched : e.target.value);
                                }}
                                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                              >
                                <option value="">
                                  default ({String(knob.default ?? "auto")})
                                </option>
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
            </>
          )}

          {tab === "test" && (
            <div className="ch-card rounded-xl p-4 space-y-3">
              <div className="font-semibold text-sm">Inline Quick Test</div>
              <label className="space-y-1"><span className="text-[var(--ch-muted)]">Target</span>
                <select value={effectiveTarget} onChange={(e) => setTestTarget(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono">
                  {pinnedRoles.map((r) => (<option key={r.id} value={r.id}>{r.label} (API Role: {r.id})</option>))}
                  <option value={draft.config_id}>Direct Config: {draft.config_id}</option>
                </select>
              </label>
              <textarea
                rows={3}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                className="w-full p-2.5 rounded-lg ch-btn font-mono"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--ch-muted)]">
                  Target: <code>{apiModelName}</code> at <code>{routerBase}</code>
                </span>
                <button
                  type="button"
                  disabled={testing}
                  onClick={handleQuickTest}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ch-btn-primary"
                >
                  <Send className="w-3.5 h-3.5" />
                  {testing ? "Streaming..." : "Send"}
                </button>
              </div>
              {testOutput && (
                <pre className="p-3 rounded-lg ch-surface font-mono whitespace-pre-wrap break-words text-[var(--ch-fg)]">
                  {testOutput}
                </pre>
              )}
            </div>
          )}

          {tab === "connect" && (
            <div className="ch-card rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="font-semibold text-sm">
                  Quick Connect ({draft.protocols.join(" + ")})
                </div>
                <button
                  type="button"
                  onClick={() => {
                    const snippet = `curl ${routerBase}/v1/chat/completions \\\n  -H "Authorization: Bearer <ROUTER_API_KEY>" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${apiModelName}","messages":[{"role":"user","content":"Hello"}],"max_tokens":400}'`;
                    navigator.clipboard?.writeText(snippet).then(() => onToast("Copied curl snippet")).catch(() => {});
                  }}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg ch-btn text-[11px]"
                >
                  <Copy className="w-3 h-3" /> Copy
                </button>
              </div>
              <div className="text-[var(--ch-muted)]">
                Zero-hop connection directly to <code>llama-swap</code> at{" "}
                <code>{routerBase}/v1</code>:
              </div>
              <pre className="p-3 rounded-lg ch-surface font-mono overflow-x-auto">
{`curl ${routerBase}/v1/chat/completions \\
  -H "Authorization: Bearer <ROUTER_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${apiModelName}",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 400
  }'`}
              </pre>
              {draft.protocols.includes("anthropic") && (
                <pre className="p-3 rounded-lg ch-surface font-mono overflow-x-auto">
{`curl ${routerBase}/v1/messages \\
  -H "Authorization: Bearer <ROUTER_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -H "anthropic-version: 2023-06-01" \\
  -d '{
    "model": "${apiModelName}",
    "max_tokens": 400,
    "messages": [{"role": "user", "content": "Hello"}]
  }'`}
                </pre>
              )}
            </div>
          )}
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
            {tab === "modify" && (
              <button
                type="button"
                disabled={saving}
                onClick={handleSave}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg font-semibold ch-btn-primary"
              >
                <Save className="w-3.5 h-3.5" />
                {saving ? "Saving..." : "Save Changes"}
              </button>
            )}
            <button
              type="button"
              onClick={() => onToggleLaunch(draft, isLoaded)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg font-semibold ${
                isLoaded ? "ch-btn-running" : "ch-btn-primary"
              }`}
            >
              {isLoaded ? (
                <>
                  <Square className="w-3 h-3 fill-current" />
                  Stop
                </>
              ) : (
                <>
                  <Play className="w-3 h-3 fill-current" />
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
