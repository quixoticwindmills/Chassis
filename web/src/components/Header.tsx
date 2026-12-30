import { useId, useMemo, useState } from "react";
import { Globe, PanelRight, Play, RefreshCw, Search } from "lucide-react";
import type { TelemetrySnapshot } from "../api/useTelemetryStream";
import type {
  CoreTab,
  HardwareProfile,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  RouterStatus,
  SettingsConfig,
} from "../types/chassis";
import { fmtGiB, tempColor, tempLabel } from "../utils/format";

interface HeaderProps {
  hardware: HardwareProfile | null;
  liveGpus: Record<string, LiveGpuTelemetry>;
  liveHost: LiveHostTelemetry | null;
  telemetryHistory: TelemetrySnapshot[];
  settings: SettingsConfig;
  routerStatus: RouterStatus | null;
  runningCount: number;
  pendingStaged: boolean;
  navCollapsed: boolean;
  rightOpen: boolean;
  onOpenCommandPalette: () => void;
  onRefresh: () => void;
  onToggleServing: () => void;
  onResumeRouter: () => void;
  onNavigate: (tab: CoreTab) => void;
}

type GraphMetric = "util" | "power";

const GRAPH_STORAGE_KEY = "chassis.headerGraphMetric";
const GRAPH_WINDOW_SAMPLES = 60;

function readInitialGraphMetric(): GraphMetric {
  try {
    const saved = window.localStorage.getItem(GRAPH_STORAGE_KEY);
    if (saved === "power" || saved === "util") return saved;
  } catch {
    // ignore storage errors
  }
  return "util";
}

export function Header({
  hardware,
  liveGpus,
  liveHost,
  telemetryHistory,
  settings,
  routerStatus,
  runningCount,
  pendingStaged,
  navCollapsed,
  rightOpen,
  onOpenCommandPalette,
  onRefresh,
  onToggleServing,
  onResumeRouter,
  onNavigate,
}: HeaderProps) {
  const [graphMetric, setGraphMetric] = useState<GraphMetric>(readInitialGraphMetric);
  const [hoveredItem, setHoveredItem] = useState<string | null>(null);
  const gradientId = useId();

  const gpus = hardware?.gpus ?? [];
  const ramTotal = liveHost?.ram_total_mib ?? hardware?.host_memory.ram_total_mib ?? 0;
  const ramUsed =
    liveHost?.ram_used_mib ??
    (hardware
      ? Math.max(0, hardware.host_memory.ram_total_mib - hardware.host_memory.ram_available_mib)
      : 0);
  const ramAvail = liveHost?.ram_available_mib ?? Math.max(0, ramTotal - ramUsed);
  const swapTotal = hardware?.host_memory.swap_total_mib ?? 0;
  const swapUsed = liveHost?.swap_used_mib ?? 0;
  const ramPct = ramTotal > 0 ? Math.min(100, Math.max(0, (ramUsed / ramTotal) * 100)) : 0;

  const routerRunning = Boolean(routerStatus?.process.running || routerStatus?.live.connected);
  const routerPort = settings.router_port || 8080;

  const toggleGraphMetric = () => {
    setGraphMetric((prev) => {
      const next: GraphMetric = prev === "util" ? "power" : "util";
      try {
        window.localStorage.setItem(GRAPH_STORAGE_KEY, next);
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  // Build rolling time-series for the header sparkline (latest GRAPH_WINDOW_SAMPLES ticks)
  const series = useMemo(() => {
    if (gpus.length === 0) {
      return { values: [] as number[], current: null as number | null, peak: 0, avg: 0, maxScale: 100 };
    }

    const extractPoint = (gpuMap: Record<string, LiveGpuTelemetry>): number | null => {
      if (graphMetric === "util") {
        const vals = gpus
          .map((g) => gpuMap[g.gpu_uuid]?.gpu_util_pct)
          .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
        if (vals.length === 0) return null;
        return Math.min(100, Math.max(0, vals.reduce((a, b) => a + b, 0) / gpus.length));
      }
      const vals = gpus
        .map((g) => gpuMap[g.gpu_uuid]?.power_w)
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
      if (vals.length === 0) return null;
      return Math.max(0, vals.reduce((a, b) => a + b, 0));
    };

    const windowSnaps = telemetryHistory.slice(-GRAPH_WINDOW_SAMPLES);
    const pts: number[] = [];
    for (const snap of windowSnaps) {
      const v = extractPoint(snap.gpus);
      if (v !== null) pts.push(v);
    }

    const liveCurrent = extractPoint(liveGpus);
    if (pts.length === 0 && liveCurrent !== null) {
      pts.push(liveCurrent);
    }

    const current = liveCurrent ?? (pts.length > 0 ? pts[pts.length - 1] : null);
    const peak = pts.length > 0 ? Math.max(...pts) : 0;
    const avg = pts.length > 0 ? pts.reduce((a, b) => a + b, 0) / pts.length : 0;

    let maxScale = 100;
    if (graphMetric === "power") {
      const totalCap = gpus.reduce(
        (acc, g) => acc + (g.power_default_w ?? g.power_max_w ?? 350),
        0,
      );
      maxScale = Math.max(100, totalCap, peak * 1.15);
    }

    return { values: pts, current, peak, avg, maxScale };
  }, [gpus, graphMetric, liveGpus, telemetryHistory]);

  // SVG geometry for horizontal time-series graph (right-aligned rolling window)
  const vbW = 152;
  const vbH = 26;
  const padY = 2.5;
  const plotH = vbH - padY * 2;
  const sparkCoords = useMemo(() => {
    const vals = series.values;
    if (vals.length === 0) return [] as readonly [number, number][];
    const totalSlots = Math.max(GRAPH_WINDOW_SAMPLES - 1, 1);
    const startSlot = GRAPH_WINDOW_SAMPLES - vals.length;
    return vals.map((v, idx) => {
      const slot = startSlot + idx;
      const x = (slot / totalSlots) * vbW;
      const frac = Math.min(1, Math.max(0, v / Math.max(1, series.maxScale)));
      const y = padY + plotH - frac * plotH;
      return [x, y] as const;
    });
  }, [series.values, series.maxScale, plotH]);

  const sparkLinePts = sparkCoords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const sparkAreaPts =
    sparkCoords.length > 1
      ? `${sparkCoords[0][0].toFixed(1)},${(padY + plotH).toFixed(1)} ${sparkLinePts} ${sparkCoords[sparkCoords.length - 1][0].toFixed(1)},${(padY + plotH).toFixed(1)}`
      : "";
  const lastCoord = sparkCoords.length > 0 ? sparkCoords[sparkCoords.length - 1] : null;
  const graphColor = graphMetric === "util" ? "var(--bar-weights)" : "var(--ch-accent)";

  return (
    <header
      className="shrink-0 z-30 border-b ch-divider flex items-stretch"
      style={{ backgroundColor: "var(--ch-sidebar)" }}
    >
      {/* Left Brand Column — aligned with the left navigation rail */}
      <div
        className={`shrink-0 flex items-center justify-center ${
          navCollapsed
            ? "px-4"
            : "px-4 md:w-44 md:px-3 md:border-r ch-divider"
        }`}
      >
        <button
          type="button"
          onClick={() => onNavigate("launchpad")}
          className="text-center focus:outline-none group cursor-pointer"
        >
          <span className="text-lg font-extrabold uppercase tracking-[0.24em] leading-none text-[var(--ch-fg)] group-hover:text-[var(--ch-accent)] transition-colors">
            CHASSIS
          </span>
        </button>
      </div>

      {/* Main Header Row — left edge aligns with <main> content panel directly beneath */}
      <div className="flex-1 min-w-0 px-4 sm:px-6 py-2 flex items-center justify-between gap-4">
        {/* Top Telemetry Panel: RAM + per-GPU vertical bars + rolling GPU Activity/Power graph */}
        <div className="flex items-center rounded-lg border ch-divider px-2.5 py-1.5 gap-3 ch-card min-w-0">
          {/* Vertical Bars Cluster */}
          <div className="flex items-end gap-1.5 shrink-0">
            {/* First Bar: System RAM (neutral blue-grey) */}
            <div
              className="relative flex flex-col items-center"
              onMouseEnter={() => setHoveredItem("ram")}
              onMouseLeave={() => setHoveredItem((cur) => (cur === "ram" ? null : cur))}
            >
              <button
                type="button"
                onClick={() => onNavigate("rig")}
                onFocus={() => setHoveredItem("ram")}
                onBlur={() => setHoveredItem((cur) => (cur === "ram" ? null : cur))}
                aria-label={`System RAM ${Math.round(ramPct)}% used`}
                className="flex flex-col items-center gap-0.5 cursor-pointer focus:outline-none group"
              >
                <div
                  className="relative w-2.5 h-7 rounded-[3px] overflow-hidden border transition-colors group-hover:border-[var(--ch-muted)]"
                  style={{
                    backgroundColor: "var(--ch-surface)",
                    borderColor: "var(--ch-border)",
                  }}
                >
                  <div
                    className="absolute bottom-0 inset-x-0 transition-all duration-300"
                    style={{
                      height: `${ramPct}%`,
                      minHeight: ramUsed > 0 ? "2px" : "0px",
                      backgroundColor: "var(--bar-sys-ram)",
                    }}
                  />
                </div>
                <span className="text-[9px] font-mono leading-none text-[var(--ch-muted)]">R</span>
              </button>

              {hoveredItem === "ram" && (
                <div
                  role="tooltip"
                  className="absolute top-full left-0 mt-2.5 z-50 w-52 rounded-lg border ch-divider p-2.5 shadow-xl pointer-events-none text-left text-[11px]"
                  style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
                >
                  <div className="flex items-center justify-between gap-2 pb-1.5 mb-1.5 border-b ch-divider">
                    <span className="font-semibold flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 rounded-sm shrink-0"
                        style={{ backgroundColor: "var(--bar-sys-ram)" }}
                      />
                      System RAM
                    </span>
                    <span className="font-mono tnum text-[var(--ch-muted)]">
                      {Math.round(ramPct)}%
                    </span>
                  </div>
                  <div className="space-y-1 font-mono tnum">
                    <div className="flex justify-between">
                      <span className="font-sans text-[var(--ch-muted)]">Used</span>
                      <span>
                        {fmtGiB(ramUsed)} / {fmtGiB(ramTotal)} GiB
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="font-sans text-[var(--ch-muted)]">Available</span>
                      <span>{fmtGiB(ramAvail)} GiB</span>
                    </div>
                    {(swapTotal > 0 || swapUsed > 0) && (
                      <div className="flex justify-between">
                        <span className="font-sans text-[var(--ch-muted)]">Swap</span>
                        <span>
                          {fmtGiB(swapUsed)}
                          {swapTotal > 0 ? ` / ${fmtGiB(swapTotal)}` : ""} GiB
                        </span>
                      </div>
                    )}
                  </div>
                  <div className="mt-2 pt-1.5 border-t ch-divider text-[10px] text-[var(--ch-muted)]">
                    Click to open Rig monitor
                  </div>
                </div>
              )}
            </div>

            {/* Subtle divider between RAM and GPU bars */}
            {gpus.length > 0 && (
              <div
                className="h-6 w-px mx-0.5 self-center shrink-0"
                style={{ backgroundColor: "var(--ch-border)" }}
              />
            )}

            {/* Per-GPU Vertical Bars (height = VRAM %, color = GPU temp) */}
            {gpus.length === 0 ? (
              <button
                type="button"
                onClick={() => onNavigate("rig")}
                className="px-1.5 text-[11px] font-mono text-[var(--ch-muted)] hover:text-[var(--ch-fg)] cursor-pointer self-center"
              >
                No GPU
              </button>
            ) : (
              gpus.map((g) => {
                const live = liveGpus[g.gpu_uuid];
                const usedMib = Math.max(0, live?.vram_used_mib ?? 0);
                const totalMib = Math.max(1, g.vram_total_mib);
                const vramPct = Math.min(100, Math.max(0, (usedMib / totalMib) * 100));
                const tempC = live?.temp_c ?? null;
                const barColor = tempColor(tempC, settings.temp_warn_c, settings.temp_crit_c);
                const hoverKey = `gpu:${g.gpu_uuid}`;
                const powerLimit = g.power_default_w ?? g.power_max_w;

                return (
                  <div
                    key={g.gpu_uuid}
                    className="relative flex flex-col items-center"
                    onMouseEnter={() => setHoveredItem(hoverKey)}
                    onMouseLeave={() => setHoveredItem((cur) => (cur === hoverKey ? null : cur))}
                  >
                    <button
                      type="button"
                      onClick={() => onNavigate("rig")}
                      onFocus={() => setHoveredItem(hoverKey)}
                      onBlur={() => setHoveredItem((cur) => (cur === hoverKey ? null : cur))}
                      aria-label={`GPU ${g.index} VRAM ${Math.round(vramPct)}%${tempC != null ? `, ${tempC}°C` : ""}`}
                      className="flex flex-col items-center gap-0.5 cursor-pointer focus:outline-none group"
                    >
                      <div
                        className="relative w-2.5 h-7 rounded-[3px] overflow-hidden border transition-colors group-hover:border-[var(--ch-muted)]"
                        style={{
                          backgroundColor: "var(--ch-surface)",
                          borderColor: "var(--ch-border)",
                        }}
                      >
                        <div
                          className="absolute bottom-0 inset-x-0 transition-all duration-300"
                          style={{
                            height: `${vramPct}%`,
                            minHeight: usedMib > 0 ? "2px" : "0px",
                            backgroundColor: barColor,
                          }}
                        />
                      </div>
                      <span className="text-[9px] font-mono leading-none text-[var(--ch-muted)]">
                        {g.index}
                      </span>
                    </button>

                    {hoveredItem === hoverKey && (
                      <div
                        role="tooltip"
                        className="absolute top-full left-0 mt-2.5 z-50 w-60 rounded-lg border ch-divider p-2.5 shadow-xl pointer-events-none text-left text-[11px]"
                        style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
                      >
                        <div className="flex items-center justify-between gap-2 pb-1.5 mb-1.5 border-b ch-divider">
                          <div className="min-w-0">
                            <div className="font-semibold flex items-center gap-1.5">
                              <span>GPU {g.index}</span>
                              <span className="text-[9px] font-mono uppercase px-1 py-0.5 rounded border ch-divider text-[var(--ch-muted)]">
                                {g.display_attached ? "Disp" : "Hdls"}
                              </span>
                            </div>
                            <div className="text-[10px] text-[var(--ch-muted)] truncate">
                              {g.name}
                            </div>
                          </div>
                          <span
                            className="font-mono tnum text-xs font-semibold shrink-0"
                            style={{ color: barColor }}
                          >
                            {tempC != null ? `${tempC}°C` : "—"}
                          </span>
                        </div>

                        <div className="space-y-1 font-mono tnum">
                          <div className="flex justify-between gap-2">
                            <span className="font-sans text-[var(--ch-muted)]">VRAM</span>
                            <span>
                              {fmtGiB(usedMib)} / {fmtGiB(totalMib)} GiB ({Math.round(vramPct)}%)
                            </span>
                          </div>
                          <div className="flex justify-between gap-2">
                            <span className="font-sans text-[var(--ch-muted)]">Activity</span>
                            <span>
                              {live?.gpu_util_pct != null ? `${Math.round(live.gpu_util_pct)}%` : "—"}
                            </span>
                          </div>
                          <div className="flex justify-between gap-2">
                            <span className="font-sans text-[var(--ch-muted)]">Power</span>
                            <span>
                              {live?.power_w != null
                                ? `${Math.round(live.power_w)}W${powerLimit ? ` / ${Math.round(powerLimit)}W` : ""}`
                                : "—"}
                            </span>
                          </div>
                          <div className="flex justify-between gap-2">
                            <span className="font-sans text-[var(--ch-muted)]">Thermal</span>
                            <span style={{ color: barColor }}>
                              {tempLabel(tempC, settings.temp_warn_c, settings.temp_crit_c)}
                              {tempC != null ? ` (${tempC}°C)` : ""}
                            </span>
                          </div>
                        </div>

                        <div className="mt-2 pt-1.5 border-t ch-divider text-[10px] text-[var(--ch-muted)]">
                          Click to open Rig monitor
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>

          {/* Horizontal Time-Series Graph: Overall GPU Activity (%) or Total Power (W) — click to toggle */}
          {gpus.length > 0 && (
            <div
              className="relative border-l ch-divider pl-3 flex items-center"
              onMouseEnter={() => setHoveredItem("graph")}
              onMouseLeave={() => setHoveredItem((cur) => (cur === "graph" ? null : cur))}
            >
              <button
                type="button"
                onClick={toggleGraphMetric}
                onFocus={() => setHoveredItem("graph")}
                onBlur={() => setHoveredItem((cur) => (cur === "graph" ? null : cur))}
                aria-label={
                  graphMetric === "util"
                    ? "Overall GPU activity graph. Click to switch to power consumption."
                    : "Total GPU power consumption graph. Click to switch to GPU activity."
                }
                className="flex items-center gap-2.5 cursor-pointer focus:outline-none group"
              >
                <div
                  className="rounded border overflow-hidden transition-colors group-hover:border-[var(--ch-muted)]"
                  style={{
                    backgroundColor: "var(--ch-surface)",
                    borderColor: "var(--ch-border)",
                  }}
                >
                  <svg
                    viewBox={`0 0 ${vbW} ${vbH}`}
                    className="w-28 sm:w-40 h-7 block"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    <defs>
                      <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={graphColor} stopOpacity="0.34" />
                        <stop offset="100%" stopColor={graphColor} stopOpacity="0.02" />
                      </linearGradient>
                    </defs>

                    {/* Subtle midline reference */}
                    <line
                      x1={0}
                      y1={vbH / 2}
                      x2={vbW}
                      y2={vbH / 2}
                      stroke="var(--ch-border)"
                      strokeDasharray="2 3"
                      strokeWidth="0.75"
                    />

                    {sparkAreaPts && <polygon points={sparkAreaPts} fill={`url(#${gradientId})`} />}

                    {sparkCoords.length > 1 && (
                      <polyline
                        points={sparkLinePts}
                        fill="none"
                        stroke={graphColor}
                        strokeWidth="1.5"
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />
                    )}

                    {lastCoord && (
                      <circle
                        cx={lastCoord[0]}
                        cy={lastCoord[1]}
                        r="2"
                        fill={graphColor}
                      />
                    )}
                  </svg>
                </div>

                <div className="flex flex-col items-end justify-center w-11 shrink-0 leading-tight">
                  <span className="font-mono tnum text-[11px] font-semibold">
                    {series.current != null
                      ? graphMetric === "util"
                        ? `${Math.round(series.current)}%`
                        : `${Math.round(series.current)}W`
                      : "—"}
                  </span>
                  <span className="font-mono text-[9px] uppercase tracking-wider text-[var(--ch-muted)]">
                    {graphMetric === "util" ? "GPU" : "PWR"}
                  </span>
                </div>
              </button>

              {hoveredItem === "graph" && (
                <div
                  role="tooltip"
                  className="absolute top-full left-0 mt-2.5 z-50 w-64 rounded-lg border ch-divider p-2.5 shadow-xl pointer-events-none text-left text-[11px]"
                  style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
                >
                  <div className="flex items-center justify-between gap-2 pb-1.5 mb-1.5 border-b ch-divider">
                    <span className="font-semibold flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 rounded-full shrink-0"
                        style={{ backgroundColor: graphColor }}
                      />
                      {graphMetric === "util" ? "Overall GPU Activity" : "Total GPU Power"}
                    </span>
                    <span className="font-mono text-[10px] text-[var(--ch-muted)]">
                      {series.values.length}s window
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 pb-2 mb-2 border-b ch-divider font-mono tnum text-center">
                    <div>
                      <div className="font-sans text-[10px] text-[var(--ch-muted)]">Now</div>
                      <div className="font-semibold">
                        {series.current != null
                          ? graphMetric === "util"
                            ? `${Math.round(series.current)}%`
                            : `${Math.round(series.current)}W`
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="font-sans text-[10px] text-[var(--ch-muted)]">Avg</div>
                      <div>
                        {series.values.length > 0
                          ? graphMetric === "util"
                            ? `${Math.round(series.avg)}%`
                            : `${Math.round(series.avg)}W`
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="font-sans text-[10px] text-[var(--ch-muted)]">Peak</div>
                      <div>
                        {series.values.length > 0
                          ? graphMetric === "util"
                            ? `${Math.round(series.peak)}%`
                            : `${Math.round(series.peak)}W`
                          : "—"}
                      </div>
                    </div>
                  </div>

                  <div className="space-y-1 font-mono tnum text-[10px]">
                    {gpus.map((g) => {
                      const live = liveGpus[g.gpu_uuid];
                      return (
                        <div key={g.gpu_uuid} className="flex justify-between gap-2">
                          <span className="text-[var(--ch-muted)]">GPU {g.index}</span>
                          <span>
                            {live?.gpu_util_pct != null ? `${Math.round(live.gpu_util_pct)}%` : "—"}
                            {" · "}
                            {live?.power_w != null ? `${Math.round(live.power_w)}W` : "—"}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  <div className="mt-2 pt-1.5 border-t ch-divider text-[10px] text-[var(--ch-muted)]">
                    Click to switch to{" "}
                    {graphMetric === "util" ? "Total Power (W)" : "GPU Activity (%)"}
                  </div>
                </div>
              )}
            </div>
          )}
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
      </div>
    </header>
  );
}
