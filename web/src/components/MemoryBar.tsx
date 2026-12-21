import type { MemorySimulation } from "../types/chassis";
import { fmtGiB } from "../utils/format";

interface MemoryBarProps {
  sim: MemorySimulation;
  compact?: boolean;
  poolLabel?: string;
}

export function MemoryBar({ sim, compact = false, poolLabel }: MemoryBarProps) {
  const cap = Math.max(1, sim.target_vram_mib);
  const wPct = Math.min(100, (sim.weights_mib / cap) * 100);
  const kvPct = Math.min(Math.max(0, 100 - wPct), (sim.kv_cache_mib / cap) * 100);
  const ovPct = Math.min(Math.max(0, 100 - wPct - kvPct), (sim.compute_overhead_mib / cap) * 100);
  const ramPct =
    sim.target_ram_mib > 0 ? Math.min(100, (sim.estimated_ram_mib / sim.target_ram_mib) * 100) : 0;
  const showRam = sim.estimated_ram_mib > 1024;

  return (
    <div className="space-y-1.5 text-xs tnum">
      {!compact && (
        <div className="flex items-center justify-between">
          <span className="font-medium">
            VRAM Breakdown {poolLabel ? <span className="font-mono text-[var(--ch-muted)]">({poolLabel})</span> : null}
          </span>
          <span
            className={`px-2 py-0.5 rounded-full font-medium ${sim.fits_vram ? "ch-pill-ok" : "ch-pill-err"}`}
          >
            {sim.fits_vram ? "Fits Pool" : "Exceeds Pool"} · {fmtGiB(sim.estimated_vram_mib)} /{" "}
            {fmtGiB(sim.target_vram_mib)} GB
          </span>
        </div>
      )}

      {/* Segmented VRAM bar: Model Weights | KV Cache | Compute Overhead */}
      <div
        className={`${compact ? "h-1.5" : "h-2.5"} w-full rounded-full overflow-hidden flex`}
        style={{ backgroundColor: "color-mix(in srgb, var(--ch-border) 70%, transparent)" }}
        title={`Model Weights: ${fmtGiB(sim.weights_mib)} GB · KV Cache: ${fmtGiB(sim.kv_cache_mib)} GB · Overhead: ${fmtGiB(sim.compute_overhead_mib)} GB`}
      >
        <div
          className="h-full transition-all duration-200"
          style={{ width: `${wPct}%`, backgroundColor: sim.fits_vram ? "var(--bar-weights)" : "var(--ch-err)" }}
        />
        <div
          className="h-full transition-all duration-200"
          style={{ width: `${kvPct}%`, backgroundColor: "var(--bar-kv)" }}
        />
        <div
          className="h-full transition-all duration-200"
          style={{ width: `${ovPct}%`, backgroundColor: "var(--bar-overhead)" }}
        />
      </div>

      {/* Explicit Weights vs KV Cache legend */}
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] font-mono text-[var(--ch-muted)]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-sm inline-block" style={{ backgroundColor: "var(--bar-weights)" }} />
            Model {fmtGiB(sim.weights_mib)}G
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-sm inline-block" style={{ backgroundColor: "var(--bar-kv)" }} />
            KV {fmtGiB(sim.kv_cache_mib)}G
          </span>
          {!compact && (
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-sm inline-block" style={{ backgroundColor: "var(--bar-overhead)" }} />
              Overhead {fmtGiB(sim.compute_overhead_mib)}G
            </span>
          )}
        </div>
        {compact && (
          <span style={{ color: sim.fits_vram ? "var(--ch-muted)" : "var(--ch-err)" }}>
            {fmtGiB(sim.estimated_vram_mib)} / {fmtGiB(sim.target_vram_mib)}G
          </span>
        )}
      </div>

      {/* Optional Host RAM bar for hybrid MoE / RAM offload */}
      {!compact && showRam && (
        <div className="pt-1.5 space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--ch-muted)]">Host RAM (MoE / Offload)</span>
            <span className="font-mono text-[var(--ch-muted)]">
              {fmtGiB(sim.estimated_ram_mib)} / {fmtGiB(sim.target_ram_mib)} GB
            </span>
          </div>
          <div
            className="h-1.5 w-full rounded-full overflow-hidden"
            style={{ backgroundColor: "color-mix(in srgb, var(--ch-border) 70%, transparent)" }}
          >
            <div
              className="h-full rounded-full transition-all duration-200"
              style={{
                width: `${ramPct}%`,
                backgroundColor: sim.fits_ram ? "var(--bar-ram)" : "var(--ch-err)",
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
