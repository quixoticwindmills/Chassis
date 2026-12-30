import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { ChevronDown } from "lucide-react";
import type {
  CompatibilityResult,
  EngineSummary,
  GpuInfo,
  ModelArtifact,
  RunConfig,
} from "../../types/chassis";
import { fmtCtx } from "../../utils/format";

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144] as const;

export function parseContextInput(raw: string): number | null {
  const cleaned = raw.trim().replace(/,/g, "").toLowerCase();
  if (!cleaned) return null;
  const kMatch = cleaned.match(/^(\d+(?:\.\d+)?)k$/);
  if (kMatch) {
    const value = Math.round(Number(kMatch[1]) * 1024);
    return Number.isFinite(value) && value > 0 ? value : null;
  }
  if (/^\d+$/.test(cleaned)) {
    const value = Number(cleaned);
    return Number.isFinite(value) && value > 0 ? value : null;
  }
  return null;
}

interface ContextComboboxProps {
  value: number;
  input: string;
  setInput: (value: string) => void;
  onCommit: (raw: string) => void;
  onChange: (value: number) => void;
  trainingContext?: number | null;
}

function ContextCombobox({
  value,
  input,
  setInput,
  onCommit,
  onChange,
  trainingContext,
}: ContextComboboxProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const presets = [
    ...CONTEXT_PRESETS,
    ...(trainingContext && trainingContext > 0 && !CONTEXT_PRESETS.includes(trainingContext as (typeof CONTEXT_PRESETS)[number])
      ? [trainingContext]
      : []),
  ];

  useEffect(() => {
    const close = (event: MouseEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const selectPreset = (next: number) => {
    setInput(String(next));
    onChange(next);
    setOpen(false);
  };

  return (
    <div ref={containerRef} className="relative">
      <input
        type="text"
        inputMode="numeric"
        aria-label="Context length (n_ctx)"
        aria-expanded={open}
        aria-controls="context-preset-menu"
        value={input}
        placeholder="e.g. 32768 or 48k"
        onFocus={() => setOpen(true)}
        onChange={(event) => {
          const raw = event.target.value;
          setInput(raw);
          const parsed = parseContextInput(raw);
          if (parsed !== null && parsed >= 256) onChange(parsed);
        }}
        onBlur={() => onCommit(input)}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            onCommit(input);
          } else if (event.key === "Escape") {
            setOpen(false);
          }
        }}
        className="w-full px-2.5 pr-9 py-1.5 rounded-lg ch-btn font-mono"
      />
      <button
        type="button"
        aria-label="Open context presets"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
        className="absolute right-1 top-1/2 -translate-y-1/2 p-1.5 rounded-md text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
      >
        <ChevronDown className="w-3.5 h-3.5" />
      </button>
      {open && (
        <div
          id="context-preset-menu"
          role="menu"
          className="absolute z-20 left-0 right-0 top-full mt-1 p-1 rounded-lg border ch-divider ch-card shadow-xl grid grid-cols-2 gap-1"
        >
          {presets.map((preset) => (
            <button
              key={preset}
              type="button"
              role="menuitem"
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => selectPreset(preset)}
              className={`px-2 py-1 rounded-md text-left font-mono ch-btn ${preset === value ? "ch-btn-primary" : ""}`}
            >
              {fmtCtx(preset)}
              {preset === trainingContext ? " · train" : ""}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export interface EngineAndComputeSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  engines: EngineSummary[];
  compatMap: Record<string, CompatibilityResult>;
  selectedEngine?: EngineSummary;
  kvOptions: string[];
  gpus: GpuInfo[];
  artifact?: ModelArtifact;
  nCtxInput: string;
  setNCtxInput: (value: string) => void;
  commitContextInput: (raw: string) => void;
  toggleGpuPool: (pool: string) => void;
  memoryBar: import("react").ReactNode;
}

export function EngineAndComputeSection({
  draft,
  setDraft,
  engines,
  compatMap,
  selectedEngine,
  kvOptions,
  gpus,
  artifact,
  nCtxInput,
  setNCtxInput,
  commitContextInput,
  toggleGpuPool,
  memoryBar,
}: EngineAndComputeSectionProps) {
  const compatibility = compatMap[draft.engine_component];
  const compatibilityClass =
    compatibility?.status === "optimal" || compatibility?.status === "compatible"
      ? "ch-pill-ok"
      : compatibility?.status === "missing_prereqs"
        ? "ch-pill-warn"
        : "ch-pill-err";
  const asymmetricKv = selectedEngine?.memory?.supports_asymmetric_kv === false;
  const supportedOffloads = selectedEngine?.memory?.offload_strategies ?? [];
  const offloadUnsupported =
    supportedOffloads.length > 0 &&
    !supportedOffloads.includes(draft.placement.offload_strategy);
  const reasoningUnsupported = selectedEngine?.has_reasoning === false;
  const offloadOptions = [
    { value: "vram_only", label: "VRAM Only" },
    { value: "moe_ram_offload", label: "MoE RAM Offload" },
    { value: "tiered_ssd_offload", label: "Tiered SSD Offload" },
  ] as const;

  return (
    <div className="space-y-3.5">
      {memoryBar}

      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
          <span>Engine</span>
          {(compatibility || (selectedEngine && !selectedEngine.matches_hardware)) && (
            <span className={`px-1.5 py-0.5 rounded text-[10px] ${compatibility ? compatibilityClass : "ch-pill-err"}`}>
              {compatibility?.status ?? "incompatible HW"}
            </span>
          )}
        </span>
        <select
          value={draft.engine_component}
          onChange={(event) => setDraft({ ...draft, engine_component: event.target.value })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        >
          {!engines.some((engine) => engine.id === draft.engine_component) && (
            <option value={draft.engine_component}>{draft.engine_component} (uninstalled)</option>
          )}
          {engines.map((engine) => {
            const result = compatMap[engine.id];
            const status = result
              ? result.status
              : engine.matches_hardware
                ? "hw ok"
                : "hw mismatch";
            return (
              <option key={engine.id} value={engine.id}>
                {engine.id} — {status}
                {engine.installed ? "" : " (not installed)"}
              </option>
            );
          })}
        </select>
      </label>

      <div className={`space-y-1.5 ${gpus.length === 0 ? "opacity-50" : ""}`}>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--ch-muted)]">Target GPUs</span>
          {gpus.length === 0 && <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">No GPUs detected</span>}
        </div>
        <div className="flex flex-wrap gap-2">
          {gpus.length === 0 ? (
            <span className="text-[var(--ch-muted)]">No target GPUs available</span>
          ) : (
            gpus.map((gpu) => {
              const active = draft.placement.gpus.some((binding) => binding.pool === gpu.pool);
              return (
                <button
                  key={gpu.gpu_uuid}
                  type="button"
                  disabled={gpus.length === 0}
                  onClick={() => toggleGpuPool(gpu.pool)}
                  className={`px-2.5 py-1 rounded-lg border font-mono ${active ? "ch-btn-primary" : "ch-btn"}`}
                >
                  {gpu.pool} · {gpu.name}
                </button>
              );
            })
          )}
        </div>
      </div>

      <div className="space-y-1">
        <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
          <span>Context (n_ctx)</span>
          <span className="font-mono text-[10px] text-[var(--ch-muted)]">{fmtCtx(draft.runtime.n_ctx)}</span>
        </span>
        <ContextCombobox
          value={draft.runtime.n_ctx}
          input={nCtxInput}
          setInput={setNCtxInput}
          onCommit={commitContextInput}
          onChange={(next) =>
            setDraft((previous) =>
              previous ? { ...previous, runtime: { ...previous.runtime, n_ctx: next } } : previous,
            )
          }
          trainingContext={artifact?.n_ctx_train}
        />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <label className="space-y-1">
          <span className="text-[var(--ch-muted)]">KV Quant (K)</span>
          <select
            value={draft.runtime.kv_quant.k}
            onChange={(event) =>
              setDraft({
                ...draft,
                runtime: {
                  ...draft.runtime,
                  kv_quant: {
                    ...draft.runtime.kv_quant,
                    k: event.target.value,
                    ...(asymmetricKv ? { v: event.target.value } : {}),
                  },
                },
              })
            }
            className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
          >
            {!kvOptions.includes(draft.runtime.kv_quant.k) && (
              <option value={draft.runtime.kv_quant.k}>{draft.runtime.kv_quant.k} · custom</option>
            )}
            {kvOptions.map((option) => <option key={option} value={option}>{option}</option>)}
          </select>
        </label>
        <label className={`space-y-1 ${asymmetricKv ? "opacity-50" : ""}`}>
          <span className="text-[var(--ch-muted)] flex items-center justify-between gap-1">
            <span>KV Quant (V)</span>
            {asymmetricKv && <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">Synced to K</span>}
          </span>
          <select
            value={asymmetricKv ? draft.runtime.kv_quant.k : draft.runtime.kv_quant.v}
            disabled={asymmetricKv}
            onChange={(event) =>
              setDraft({
                ...draft,
                runtime: {
                  ...draft.runtime,
                  kv_quant: { ...draft.runtime.kv_quant, v: event.target.value },
                },
              })
            }
            className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono disabled:cursor-not-allowed"
          >
            {!kvOptions.includes(draft.runtime.kv_quant.v) && (
              <option value={draft.runtime.kv_quant.v}>{draft.runtime.kv_quant.v} · custom</option>
            )}
            {kvOptions.map((option) => <option key={option} value={option}>{option}</option>)}
          </select>
        </label>
      </div>

      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">Concurrency (parallel)</span>
        <input
          type="number"
          min={1}
          max={16}
          value={draft.runtime.parallel}
          onChange={(event) =>
            setDraft({
              ...draft,
              runtime: { ...draft.runtime, parallel: Math.max(1, Number(event.target.value)) },
            })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        />
      </label>

      <label className={`block space-y-1 ${offloadUnsupported ? "opacity-50" : ""}`}>
        <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
          <span>Offload Strategy</span>
          {offloadUnsupported && (
            <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">Currently unsupported</span>
          )}
        </span>
        <select
          value={draft.placement.offload_strategy}
          onChange={(event) =>
            setDraft({
              ...draft,
              placement: {
                ...draft.placement,
                offload_strategy: event.target.value as RunConfig["placement"]["offload_strategy"],
              },
            })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        >
          {offloadOptions.map((option) => {
            const unsupported = supportedOffloads.length > 0 && !supportedOffloads.includes(option.value);
            return (
              <option key={option.value} value={option.value} disabled={unsupported}>
                {option.label}{unsupported ? " — not supported" : ""}
              </option>
            );
          })}
        </select>
      </label>

      <label className={`block space-y-1 ${reasoningUnsupported ? "opacity-50" : ""}`}>
        <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
          <span>Reasoning</span>
          {reasoningUnsupported && <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">Not supported by engine</span>}
        </span>
        <select
          value={draft.reasoning_mode}
          disabled={reasoningUnsupported}
          onChange={(event) => setDraft({ ...draft, reasoning_mode: event.target.value })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn disabled:cursor-not-allowed"
        >
          <option value="off">Off</option>
          <option value="low">Low</option>
          <option value="medium">Medium</option>
          <option value="high">High</option>
          <option value="none">Not Applicable (—)</option>
        </select>
      </label>
    </div>
  );
}
