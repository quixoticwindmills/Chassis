import { Globe, PanelRight, Play, RefreshCw, Search } from "lucide-react";
import type {
  CoreTab,
  HardwareProfile,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  RouterStatus,
  SettingsConfig,
} from "../types/chassis";
import { tempColor } from "../utils/format";

interface HeaderProps {
  hardware: HardwareProfile | null;
  liveGpus: Record<string, LiveGpuTelemetry>;
  liveHost: LiveHostTelemetry | null;
  settings: SettingsConfig;
  routerStatus: RouterStatus | null;
  runningCount: number;
  pendingStaged: boolean;
  rightOpen: boolean;
  onOpenCommandPalette: () => void;
  onRefresh: () => void;
  onToggleServing: () => void;
  onResumeRouter: () => void;
  onNavigate: (tab: CoreTab) => void;
}

export function Header({
  hardware,
  liveGpus,
  liveHost,
  settings,
  routerStatus,
  runningCount,
  pendingStaged,
  rightOpen,
  onOpenCommandPalette,
  onRefresh,
  onToggleServing,
  onResumeRouter,
  onNavigate,
}: HeaderProps) {
  const gpus = hardware?.gpus ?? [];
  const ramTotal = liveHost?.ram_total_mib ?? hardware?.host_memory.ram_total_mib ?? 0;
  const ramUsed =
    liveHost?.ram_used_mib ??
    (hardware ? Math.max(0, hardware.host_memory.ram_total_mib - hardware.host_memory.ram_available_mib) : 0);

  const routerRunning = Boolean(routerStatus?.process.running || routerStatus?.live.connected);
  const routerPort = settings.router_port || 8080;

  return (
    <header
      className="shrink-0 z-30 border-b ch-divider px-4 py-2 flex items-center justify-between gap-4"
      style={{ backgroundColor: "var(--ch-sidebar)" }}
    >
      {/* Left-justified Brand + Apollo-style Stacked GPU Instrument Strip */}
      <div className="flex items-center gap-4 min-w-0">
        <button
          type="button"
          onClick={() => onNavigate("launchpad")}
          className="flex items-center gap-2 shrink-0 text-left"
        >
          <div
            className="flex h-7 w-7 items-center justify-center rounded-lg border font-bold text-xs"
            style={{
              backgroundColor: "color-mix(in srgb, var(--ch-accent) 14%, var(--ch-card))",
              borderColor: "color-mix(in srgb, var(--ch-accent) 36%, transparent)",
              color: "var(--ch-accent)",
            }}
          >
            C
          </div>
          <span className="text-sm font-semibold tracking-tight">Chassis</span>
        </button>

        {/* Stacked, left-aligned GPU instrument strip */}
        <button
          type="button"
          onClick={() => onNavigate("rig")}
          title="Click to open detailed Rig & Hardware Monitor"
          className="cursor-pointer flex items-center gap-4 rounded-lg border ch-divider px-3 py-1.5 text-left transition min-w-0 ch-card"
        >
          <div className="flex flex-col gap-1 min-w-0">
            {gpus.length === 0 ? (
              <div className="text-[11px] font-mono text-[var(--ch-muted)]">No NVIDIA GPU detected</div>
            ) : (
              gpus.map((g, idx) => {
                const live = liveGpus[g.gpu_uuid];
                const usedMib = live?.vram_used_mib ?? 0;
                const totalMib = Math.max(1, g.vram_total_mib);
                const pct = Math.min(100, Math.round((usedMib / totalMib) * 100));
                const tc = tempColor(live?.temp_c, settings.temp_warn_c, settings.temp_crit_c);
                const barColor =
                  pct > 88
                    ? "var(--ch-warn)"
                    : idx === 0
                    ? "var(--bar-weights)"
                    : "var(--ch-success)";
                return (
                  <div
                    key={g.gpu_uuid}
                    className="flex items-center gap-2.5 text-[11px] font-mono tnum leading-none"
                  >
                    <span className="w-16 font-sans font-medium shrink-0">
                      GPU {g.index}{" "}
                      <span className="text-[10px] text-[var(--ch-muted)]">
                        {g.display_attached ? "Disp" : "Hdls"}
                      </span>
                    </span>
                    <div
                      className="w-24 sm:w-28 h-1.5 rounded-full overflow-hidden shrink-0"
                      style={{ backgroundColor: "var(--ch-border)" }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${pct}%`, backgroundColor: barColor }}
                      />
                    </div>
                    <span className="w-20 text-right shrink-0">
                      {(usedMib / 1024).toFixed(1)}/{(totalMib / 1024).toFixed(0)}G
                    </span>
                    <span
                      className="w-9 text-right shrink-0 font-medium"
                      style={{ color: live?.temp_c != null ? tc : "var(--ch-muted)" }}
                    >
                      {live?.temp_c != null ? `${live.temp_c}°C` : "—"}
                    </span>
                    <span className="hidden lg:inline w-10 text-right shrink-0 text-[var(--ch-muted)]">
                      {live?.power_w != null ? `${Math.round(live.power_w)}W` : "—"}
                    </span>
                    <span
                      className="hidden lg:inline w-9 text-right shrink-0 text-[var(--ch-muted)]"
                      title="Fan speed"
                    >
                      {live?.fan_pct != null ? `${Math.round(live.fan_pct)}%` : "—"}
                    </span>
                  </div>
                );
              })
            )}
          </div>

          {/* Stacked RAM + P2P summary beside GPUs */}
          <div className="hidden md:flex flex-col gap-1 border-l ch-divider pl-3 text-[11px] font-mono leading-none shrink-0">
            {ramTotal > 0 && (
              <div>
                <span className="font-sans text-[var(--ch-muted)] mr-1.5">RAM</span>
                {(ramUsed / 1024).toFixed(0)}/{(ramTotal / 1024).toFixed(0)}G
              </div>
            )}
            <div style={{ color: hardware?.p2p_ready ? "var(--ch-success)" : "var(--ch-muted)" }}>
              {hardware?.p2p_ready ? "BAR1 P2P OK" : "P2P Off"}
            </div>
          </div>
        </button>
      </div>

      {/* Right: Inference API status pill + Search + Refresh + Right Serving Sidebar toggle */}
      <div className="flex items-center gap-2 shrink-0">
        {routerRunning ? (
          <button
            type="button"
            onClick={onToggleServing}
            title="Inference API (llama-swap) is listening. Click to toggle Model Serving panel."
            className="flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition"
            style={{
              backgroundColor: "color-mix(in srgb, var(--ch-success) 10%, transparent)",
              borderColor: "color-mix(in srgb, var(--ch-success) 32%, transparent)",
              color: "var(--ch-success)",
            }}
          >
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ backgroundColor: "var(--ch-success)" }}
            />
            {settings.lan_enabled ? (
              <span className="inline-flex items-center gap-1">
                <Globe className="h-3 w-3" /> LAN API (:{routerPort})
              </span>
            ) : (
              <span>
                API Listening (:{routerPort})
                {runningCount > 0 ? ` · ${runningCount}` : ""}
              </span>
            )}
          </button>
        ) : (
          <button
            type="button"
            onClick={onResumeRouter}
            title="Inference API proxy (llama-swap) is stopped. Click to resume."
            className="flex items-center gap-1.5 rounded-full border ch-divider px-2.5 py-1 text-[11px] ch-btn"
          >
            <Play className="h-3 w-3 text-[var(--ch-muted)]" />
            <span>API Stopped · Start</span>
          </button>
        )}

        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="flex items-center gap-1.5 px-2 py-1.5 rounded-lg text-[11px] ch-btn"
          title="Command Palette (Ctrl/Cmd+K)"
        >
          <Search className="w-3.5 h-3.5 text-[var(--ch-muted)]" />
          <kbd className="hidden sm:inline font-mono text-[10px] text-[var(--ch-muted)]">⌘K</kbd>
        </button>

        <button
          type="button"
          onClick={onRefresh}
          title="Refresh state"
          className="rounded-lg p-1.5 ch-btn text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={onToggleServing}
          title="Toggle Model Serving Panel"
          className="relative rounded-lg border p-1.5 transition"
          style={
            rightOpen
              ? {
                  backgroundColor: "color-mix(in srgb, var(--ch-accent) 14%, transparent)",
                  borderColor: "color-mix(in srgb, var(--ch-accent) 38%, transparent)",
                  color: "var(--ch-accent)",
                }
              : {
                  backgroundColor: "var(--ch-surface)",
                  borderColor: "var(--ch-border)",
                  color: "var(--ch-muted)",
                }
          }
        >
          <PanelRight className="h-3.5 w-3.5" />
          {pendingStaged && !rightOpen && (
            <span
              className="absolute -top-1 -right-1 h-2 w-2 rounded-full"
              style={{ backgroundColor: "var(--ch-warn)" }}
            />
          )}
        </button>
      </div>
    </header>
  );
}
