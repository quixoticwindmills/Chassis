import { useEffect, useRef, useState } from "react";
import { LayoutGrid, Search } from "lucide-react";
import type {
  CoreTab,
  HardwareProfile,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  SettingsConfig,
} from "../types/chassis";
import { fmtGiB, tempColor } from "../utils/format";

interface HeaderProps {
  hardware: HardwareProfile | null;
  liveGpus: Record<string, LiveGpuTelemetry>;
  liveHost: LiveHostTelemetry | null;
  settings: SettingsConfig;
  runningCount: number;
  pendingStaged: boolean;
  onOpenCommandPalette: () => void;
  onToggleServing: () => void;
  onNavigate: (tab: CoreTab) => void;
}

export function Header({
  hardware,
  liveGpus,
  liveHost,
  settings,
  runningCount,
  pendingStaged,
  onOpenCommandPalette,
  onToggleServing,
  onNavigate,
}: HeaderProps) {
  const [popOpen, setPopOpen] = useState(false);
  const popRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (popRef.current && !popRef.current.contains(e.target as Node)) {
        setPopOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const gpus = hardware?.gpus ?? [];
  const totalVram = gpus.reduce((acc, g) => acc + g.vram_total_mib, 0);
  const usedVram = gpus.reduce((acc, g) => acc + (liveGpus[g.gpu_uuid]?.vram_used_mib ?? 0), 0);
  const vramPct = totalVram > 0 ? Math.min(100, Math.round((usedVram / totalVram) * 100)) : 0;

  const ramTotal = liveHost?.ram_total_mib ?? hardware?.host_memory.ram_total_mib ?? 0;
  const ramUsed =
    liveHost?.ram_used_mib ??
    (hardware ? Math.max(0, hardware.host_memory.ram_total_mib - hardware.host_memory.ram_available_mib) : 0);
  const ramPct = ramTotal > 0 ? Math.min(100, Math.round((ramUsed / ramTotal) * 100)) : 0;
  const totalPower = gpus.reduce((acc, g) => acc + (liveGpus[g.gpu_uuid]?.power_w ?? 0), 0);

  return (
    <header
      className="sticky top-0 z-30 border-b ch-divider px-4 py-2.5 flex items-center justify-between gap-4"
      style={{ backgroundColor: "var(--ch-sidebar)" }}
    >
      {/* Left: Brand */}
      <button
        type="button"
        onClick={() => onNavigate("launchpad")}
        className="flex items-center gap-2.5 shrink-0 text-left"
      >
        <div
          className="w-7 h-7 rounded-lg flex items-center justify-center border"
          style={{
            backgroundColor: "color-mix(in srgb, var(--ch-accent) 13%, var(--ch-card))",
            borderColor: "color-mix(in srgb, var(--ch-accent) 34%, transparent)",
            color: "var(--ch-accent)",
          }}
        >
          <LayoutGrid className="w-4 h-4" />
        </div>
        <span className="font-semibold tracking-tight text-sm">Chassis</span>
      </button>

      {/* Center: Hardware-Adaptive Stacked VRAM + System RAM Bars */}
      <div className="relative flex-1 max-w-md min-w-0" ref={popRef}>
        <button
          type="button"
          onClick={() => setPopOpen((o) => !o)}
          className="w-full text-left px-3 py-1.5 rounded-lg border border-transparent hover:border-[var(--ch-border)] transition space-y-1.5"
          style={{ backgroundColor: "color-mix(in srgb, var(--ch-surface) 75%, transparent)" }}
          title="Inspect per-GPU & host RAM breakdown"
        >
          <div className="flex items-center gap-2.5 text-xs tnum">
            <span className="w-10 font-medium shrink-0 text-[var(--ch-muted)]">VRAM</span>
            <div
              className="flex-1 h-2 rounded-full overflow-hidden"
              style={{ backgroundColor: "color-mix(in srgb, var(--ch-border) 70%, transparent)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${vramPct}%`, backgroundColor: "var(--bar-weights)" }}
              />
            </div>
            <span className="w-36 text-right shrink-0 whitespace-nowrap font-mono">
              {totalVram > 0
                ? `${fmtGiB(usedVram)} / ${fmtGiB(totalVram)} GB (${gpus.length}G)`
                : "No GPU"}
            </span>
          </div>
          <div className="flex items-center gap-2.5 text-xs tnum">
            <span className="w-10 font-medium shrink-0 text-[var(--ch-muted)]">RAM</span>
            <div
              className="flex-1 h-1.5 rounded-full overflow-hidden"
              style={{ backgroundColor: "color-mix(in srgb, var(--ch-border) 70%, transparent)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${ramPct}%`, backgroundColor: "var(--bar-ram)" }}
              />
            </div>
            <span className="w-36 text-right shrink-0 whitespace-nowrap font-mono text-[var(--ch-muted)]">
              {ramTotal > 0 ? `${fmtGiB(ramUsed)} / ${fmtGiB(ramTotal)} GB` : "—"}
            </span>
          </div>
        </button>

        {popOpen && (
          <div className="absolute left-0 right-0 mt-2 z-50 ch-card rounded-xl p-3.5 shadow-2xl space-y-3 text-xs">
            <div className="flex items-center justify-between pb-2 border-b ch-divider">
              <span className="font-semibold">Hardware Memory Breakdown</span>
              <button
                type="button"
                onClick={() => {
                  setPopOpen(false);
                  onNavigate("rig");
                }}
                className="underline"
                style={{ color: "var(--ch-accent)" }}
              >
                Open Rig →
              </button>
            </div>
            <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {gpus.length === 0 ? (
                <div className="text-[var(--ch-muted)]">No NVIDIA GPUs detected.</div>
              ) : (
                gpus.map((g) => {
                  const live = liveGpus[g.gpu_uuid];
                  const used = live?.vram_used_mib ?? 0;
                  const pct = g.vram_total_mib > 0 ? Math.round((used / g.vram_total_mib) * 100) : 0;
                  const tc = tempColor(live?.temp_c, settings.temp_warn_c, settings.temp_crit_c);
                  return (
                    <div key={g.gpu_uuid} className="space-y-1 tnum">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium truncate">
                          {g.pool.toUpperCase()} · {g.name}{" "}
                          <span className="text-[var(--ch-muted)]">({g.sm_arch})</span>
                        </span>
                        <span className="font-mono shrink-0">
                          {live?.temp_c != null && (
                            <span style={{ color: tc }} className="font-semibold">
                              {live.temp_c}°C ·{" "}
                            </span>
                          )}
                          <span className="text-[var(--ch-muted)]">
                            {fmtGiB(used)}/{fmtGiB(g.vram_total_mib)}G
                          </span>
                        </span>
                      </div>
                      <div
                        className="h-1.5 rounded-full overflow-hidden"
                        style={{ backgroundColor: "var(--ch-surface)" }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${pct}%`, backgroundColor: "var(--bar-weights)" }}
                        />
                      </div>
                    </div>
                  );
                })
              )}
            </div>
            <div className="pt-2 border-t ch-divider flex items-center justify-between tnum text-[var(--ch-muted)]">
              <span>
                Host RAM: {fmtGiB(ramUsed)} / {fmtGiB(ramTotal)} GB
              </span>
              <span>
                {Math.round(totalPower)} W · {hardware?.p2p_ready ? "P2P Ready" : "No P2P"}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Right: Search & Serving Pill */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-xs ch-btn"
          title="Command Palette (Ctrl/Cmd+K)"
        >
          <Search className="w-3.5 h-3.5 text-[var(--ch-muted)]" />
          <span className="hidden sm:inline text-[var(--ch-muted)]">Search</span>
          <kbd className="hidden sm:inline font-mono text-[11px] text-[var(--ch-muted)]">⌘K</kbd>
        </button>

        <button
          type="button"
          onClick={onToggleServing}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn"
        >
          <span
            className="w-2 h-2 rounded-full"
            style={{ backgroundColor: runningCount > 0 ? "var(--ch-success)" : "var(--ch-muted)" }}
          />
          <span className="tnum">{runningCount} Active</span>
          {pendingStaged && (
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: "var(--ch-warn)" }}
              title="Staged router edits pending"
            />
          )}
        </button>
      </div>
    </header>
  );
}
