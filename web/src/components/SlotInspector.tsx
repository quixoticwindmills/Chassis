import { useEffect, useState } from "react";
import { Check, Copy, Play, Save, Send, Square, Trash2, X } from "lucide-react";
import { api } from "../api/client";
import type {
  ChatTemplateRecord,
  HardwareProfile,
  LoraRecord,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  SettingsConfig,
  SlotConfig,
} from "../types/chassis";
import { estimateClientMemory, findRole, fmtCtx, fmtGiB } from "../utils/format";
import { MemoryBar } from "./MemoryBar";

interface SlotInspectorProps {
  slot: SlotConfig | null;
  initialTab: "overview" | "modify" | "test" | "connect";
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  artifact?: ModelArtifact;
  family?: ModelFamily;
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  isLoaded: boolean;
  onClose: () => void;
  onSaveSlot: (updated: SlotConfig) => Promise<void>;
  onDeleteSlot: (slotId: string) => Promise<void>;
  onDuplicateSlot: (slot: SlotConfig) => void;
  onPinToRole: (roleId: string, slotId: string) => Promise<void>;
  onToggleLaunch: (slot: SlotConfig, currentlyLoaded: boolean) => void;
  onOpenVariant: (familyId: string, artifactId: string) => void;
  onToast: (msg: string) => void;
}

export function SlotInspector({
  slot,
  initialTab,
  hardware,
  settings,
  roles,
  artifact,
  family,
  templates,
  loras,
  isLoaded,
  onClose,
  onSaveSlot,
  onDeleteSlot,
  onDuplicateSlot,
  onPinToRole,
  onToggleLaunch,
  onOpenVariant,
  onToast,
}: SlotInspectorProps) {
  const [tab, setTab] = useState<"overview" | "modify" | "test" | "connect">(initialTab);
  const [draft, setDraft] = useState<SlotConfig | null>(slot);
  const [saving, setSaving] = useState(false);
  const [sim, setSim] = useState<MemorySimulation | null>(null);
  const [prompt, setPrompt] = useState("Return a JSON object with keys status and engine.");
  const [testOutput, setTestOutput] = useState<string>("");
  const [testing, setTesting] = useState(false);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, slot?.slot_id]);

  useEffect(() => {
    setDraft(slot ? structuredClone(slot) : null);
    setTestOutput("");
  }, [slot]);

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
  useEffect(() => {
    if (!draft) return;
    const localEst = estimateClientMemory(artifact, draft, poolVramMib, targetRamMib);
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
    draft?.runtime.n_ctx,
    draft?.runtime.parallel,
    draft?.runtime.kv_quant.k,
    draft?.runtime.kv_quant.v,
    draft?.placement.offload_strategy,
    draft?.placement.gpus.map((g) => g.pool).join(","),
    artifact,
    poolVramMib,
    targetRamMib,
  ]);

  if (!slot || !draft) return null;

  const role = findRole(settings.role_definitions, draft.role_id);
  const activeMode = roles?.active_mode ?? "daily_driver";
  const isPinned = Boolean(
    role.api_exposed && roles?.modes[activeMode]?.roles[role.id] === draft.slot_id,
  );
  const memorySim = sim ?? estimateClientMemory(artifact, draft, poolVramMib, targetRamMib);

  const updateSampler = <K extends keyof SlotConfig["sampler"]>(
    key: K,
    val: SlotConfig["sampler"][K],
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

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSaveSlot(draft);
      onToast(`Saved ${draft.display_name || draft.slot_id}`);
    } catch (err) {
      onToast(`Save failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const handleQuickTest = async () => {
    setTesting(true);
    setTestOutput("");
    const modelName = isPinned ? role.id : draft.slot_id;
    const routerUrl = `http://${settings.router_host}:${settings.router_port}/v1/chat/completions`;
    try {
      const t0 = performance.now();
      const res = await fetch(routerUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelName,
          messages: [{ role: "user", content: prompt }],
          max_tokens: 128,
        }),
      });
      const elapsed = Math.round(performance.now() - t0);
      if (!res.ok) {
        setTestOutput(`Router returned ${res.status} (${elapsed}ms). Ensure llama-swap is running.`);
      } else {
        const data = (await res.json()) as {
          choices?: { message?: { content?: string } }[];
        };
        const text = data.choices?.[0]?.message?.content ?? JSON.stringify(data, null, 2);
        setTestOutput(`${text}\n\n— Completed in ${elapsed} ms via ${modelName}`);
      }
    } catch (err) {
      setTestOutput(
        `Could not reach router at ${routerUrl}: ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setTesting(false);
    }
  };

  const apiModelName = isPinned ? role.id : draft.slot_id;
  const routerBase = `http://${settings.router_host}:${settings.router_port}`;

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end"
      style={{ backgroundColor: "rgba(0,0,0,0.45)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-xl h-full overflow-y-auto border-l ch-divider flex flex-col"
        style={{ backgroundColor: "var(--ch-bg)" }}
      >
        {/* Header */}
        <div className="p-5 border-b ch-divider flex items-start justify-between gap-3">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-base font-semibold truncate">
                {draft.display_name || draft.slot_id}
              </h2>
              <span
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium"
                style={{
                  backgroundColor: `color-mix(in srgb, ${role.color} 16%, transparent)`,
                  color: role.color,
                }}
              >
                <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: role.color }} />
                {role.label}
              </span>
            </div>
            <div className="text-xs font-mono text-[var(--ch-muted)]">{draft.slot_id}</div>
          </div>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg ch-btn">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Inspector Sub-tabs */}
        <div className="px-5 pt-2 border-b ch-divider flex items-center gap-1 text-xs">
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
        <div className="p-5 space-y-4 flex-1 text-xs">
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
                  {artifact ? `${artifact.quant ?? artifact.format.toUpperCase()} (${fmtGiB(artifact.size_bytes / (1024 * 1024))} GB)` : "—"}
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
                      placeholder={draft.slot_id}
                      onChange={(e) => setDraft({ ...draft, display_name: e.target.value || null })}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                    />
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
                  <label className="space-y-1">
                    <span className="text-[var(--ch-muted)]">Role</span>
                    <select
                      value={draft.role_id ?? ""}
                      onChange={(e) => setDraft({ ...draft, role_id: e.target.value || null })}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
                    >
                      <option value="">Unassigned</option>
                      {settings.role_definitions.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.label}
                        </option>
                      ))}
                    </select>
                  </label>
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
                      {["f16", "bf16", "fp8", "int8", "q8_0", "q4_0"].map((q) => (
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
                      {["f16", "bf16", "fp8", "int8", "q8_0", "q4_0"].map((q) => (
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
                            offload_strategy: e.target.value as SlotConfig["placement"]["offload_strategy"],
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
                          sandbox_profile: e.target.value as SlotConfig["sandbox_profile"],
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
                    <span>Enable Vision / Multimodal (mmproj)</span>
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

                {loras.length > 0 && (
                  <div className="space-y-1.5 pt-2 border-t ch-divider">
                    <div className="text-[var(--ch-muted)]">Attached LoRAs</div>
                    <div className="flex flex-wrap gap-1.5">
                      {loras.map((l) => {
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
                    </div>
                  </div>
                )}

                {role.api_exposed && (
                  <div className="pt-2 border-t ch-divider flex items-center justify-between gap-2">
                    <span className="text-[var(--ch-muted)]">
                      Active config for <strong>{role.label}</strong> in{" "}
                      <code>{activeMode}</code>
                    </span>
                    <button
                      type="button"
                      onClick={() => onPinToRole(role.id, draft.slot_id)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ${
                        isPinned ? "ch-pill-ok font-semibold" : "ch-btn"
                      }`}
                    >
                      {isPinned && <Check className="w-3.5 h-3.5" />}
                      {isPinned ? "Active" : `Set as Active ${role.label}`}
                    </button>
                  </div>
                )}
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
                      value={draft.runtime.strip_params.join(", ")}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          runtime: {
                            ...draft.runtime,
                            strip_params: e.target.value
                              .split(",")
                              .map((x) => x.trim())
                              .filter(Boolean),
                          },
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[var(--ch-muted)]">Extra Engine CLI Args</span>
                    <input
                      type="text"
                      value={draft.runtime.extra_args.join(" ")}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          runtime: {
                            ...draft.runtime,
                            extra_args: e.target.value.trim()
                              ? e.target.value.trim().split(/\s+/)
                              : [],
                          },
                        })
                      }
                      placeholder="--flash-attn on --cache-ram 8192"
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                  </label>
                </div>
              </div>
            </>
          )}

          {tab === "test" && (
            <div className="ch-card rounded-xl p-4 space-y-3">
              <div className="font-semibold text-sm">Inline Quick Test</div>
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
              <div className="font-semibold text-sm">
                Quick Connect ({draft.protocols.join(" + ")})
              </div>
              <div className="text-[var(--ch-muted)]">
                Zero-hop connection directly to <code>llama-swap</code> at{" "}
                <code>{routerBase}/v1</code>:
              </div>
              <pre className="p-3 rounded-lg ch-surface font-mono overflow-x-auto">
{`curl ${routerBase}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${apiModelName}",
    "messages": [{"role": "user", "content": "Hello"}]
  }'`}
              </pre>
              {draft.protocols.includes("anthropic") && (
                <pre className="p-3 rounded-lg ch-surface font-mono overflow-x-auto">
{`curl ${routerBase}/v1/messages \\
  -H "Content-Type: application/json" \\
  -H "anthropic-version: 2023-06-01" \\
  -d '{
    "model": "${apiModelName}",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello"}]
  }'`}
                </pre>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div
          className="p-4 border-t ch-divider flex items-center justify-between gap-2 text-xs"
          style={{ backgroundColor: "var(--ch-sidebar)" }}
        >
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onDuplicateSlot(draft)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Copy className="w-3.5 h-3.5" />
              Duplicate
            </button>
            <button
              type="button"
              onClick={() => onDeleteSlot(draft.slot_id)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg ch-btn text-[var(--ch-err)]"
              title="Delete Launch Config"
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
