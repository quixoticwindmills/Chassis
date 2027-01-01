import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  Flame,
  Gauge,
  RefreshCw,
  Search,
  Terminal,
  Zap,
} from "lucide-react";
import { notifyAuthRequired } from "../api/client";
import type { TelemetrySnapshot } from "../api/useTelemetryStream";
import type {
  HardwareProfile,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  SettingsConfig,
  SystemStatus,
} from "../types/chassis";

interface RigPageProps {
  hardware: HardwareProfile | null;
  liveGpus: Record<string, LiveGpuTelemetry>;
  liveHost: LiveHostTelemetry | null;
  telemetryHistory: TelemetrySnapshot[];
  settings: SettingsConfig;
  systemStatus: SystemStatus | null;
  onRescanHardware: () => Promise<void>;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
  onGoToSettings: () => void;
}

/** Decode NVML clocksEventReasons / throttle bitmask into readable Apollo-style badges. */
function decodeThrottleReasons(mask: number | undefined): string[] {
  if (!mask) return ["none"];
  const reasons: string[] = [];
  if (mask & 0x1) reasons.push("gpu_idle");
  if (mask & 0x2) reasons.push("app_clock_setting");
  if (mask & 0x4) reasons.push("sw_power_cap");
  if (mask & 0x8) reasons.push("hw_slowdown");
  if (mask & 0x10) reasons.push("sync_boost");
  if (mask & 0x20) reasons.push("sw_thermal");
  if (mask & 0x40) reasons.push("hw_thermal");
  if (mask & 0x80) reasons.push("hw_power_brake");
  return reasons.length ? reasons : [`mask_0x${mask.toString(16)}`];
}

/** Interactive Apollo-style telemetry chart with Y/X labels, dashed gridlines, cap line, and hover crosshair. */
function MetricChart({
  values,
  maxVal,
  color,
  unit,
  label,
  refLine,
  refLabel,
  decimals = 0,
}: {
  values: number[];
  maxVal: number;
  color: string;
  unit: string;
  label: string;
  refLine?: number;
  refLabel?: string;
  decimals?: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const vbW = 380;
  const vbH = 148;
  const padL = 38;
  const padR = 10;
  const padT = 12;
  const padB = 22;
  const plotW = vbW - padL - padR;
  const plotH = vbH - padT - padB;

  const safeMax = Math.max(1, maxVal);
  const yTicks = [0, 0.33, 0.67, 1].map((f) => ({
    val: decimals > 0 ? Number((safeMax * f).toFixed(1)) : Math.round(safeMax * f),
    y: padT + plotH - f * plotH,
  }));

  const xCount = Math.max(2, values.length);
  const coords = values.map((v, i) => {
    const x = padL + (values.length > 1 ? (i / (values.length - 1)) * plotW : plotW);
    const y = padT + plotH - (Math.min(safeMax, Math.max(0, v)) / safeMax) * plotH;
    return [x, y] as const;
  });

  const linePts = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPts =
    coords.length > 1
      ? `${coords[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} ${linePts} ${coords[coords.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)}`
      : "";

  const last = values.length ? values[values.length - 1] : 0;
  const peak = values.length ? Math.max(...values) : 0;
  const spanSec = Math.max(1, (xCount - 1) * 2);
  const midLabel = `-${Math.round(spanSec / 2)}s`;
  const startLabel = spanSec >= 60 ? `-${(spanSec / 60).toFixed(1)}m` : `-${spanSec}s`;

  const refY =
    refLine !== undefined && refLine > 0 && refLine <= safeMax
      ? padT + plotH - (refLine / safeMax) * plotH
      : null;

  const clampedHover =
    hoverIdx !== null && values.length > 0
      ? Math.min(values.length - 1, Math.max(0, hoverIdx))
      : null;
  const hoverCoord = clampedHover !== null ? coords[clampedHover] : null;
  const hoverVal = clampedHover !== null ? values[clampedHover] : null;
  const hoverAgoSec = clampedHover !== null ? Math.max(0, (values.length - 1 - clampedHover) * 2) : 0;

  return (
    <div className="rounded-lg border ch-divider ch-surface p-3 flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between text-[11px] gap-2">
        <span className="font-medium text-[var(--ch-muted)]">{label}</span>
        <div className="font-mono tnum flex items-center gap-2 shrink-0">
          {hoverVal !== null ? (
            <span className="font-semibold">
              {hoverAgoSec === 0 ? "now" : `-${hoverAgoSec}s`}: {hoverVal.toFixed(decimals)} {unit}
            </span>
          ) : (
            <>
              <span className="text-[10px] text-[var(--ch-muted)]">
                peak {peak.toFixed(decimals)}
                {unit}
              </span>
              <span className="font-semibold">
                {last.toFixed(decimals)} {unit}
              </span>
            </>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${vbW} ${vbH}`}
        className="w-full aspect-[380/148] block select-none cursor-crosshair"
        onMouseMove={(e) => {
          if (values.length < 2) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * vbW;
          const frac = Math.min(1, Math.max(0, (relX - padL) / plotW));
          setHoverIdx(Math.round(frac * (values.length - 1)));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal gridlines + Y-axis labels */}
        {yTicks.map((t, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              x2={vbW - padR}
              y1={t.y}
              y2={t.y}
              stroke="var(--ch-border)"
              strokeWidth="1"
              strokeDasharray={idx === 0 ? undefined : "2 3"}
            />
            <text
              x={padL - 5}
              y={t.y + 3}
              textAnchor="end"
              fill="var(--ch-muted)"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              {t.val}
            </text>
          </g>
        ))}

        {/* Vertical gridlines */}
        {[0, 0.5, 1].map((f, idx) => {
          const x = padL + f * plotW;
          return (
            <line
              key={idx}
              x1={x}
              x2={x}
              y1={padT}
              y2={padT + plotH}
              stroke="var(--ch-border)"
              strokeWidth="1"
              strokeDasharray={idx === 0 ? undefined : "2 3"}
            />
          );
        })}

        {/* Optional reference line (Power Cap / Thermal Crit) */}
        {refY !== null && (
          <g>
            <line
              x1={padL}
              x2={vbW - padR}
              y1={refY}
              y2={refY}
              stroke="#f59e0b"
              strokeOpacity="0.6"
              strokeWidth="1"
              strokeDasharray="4 3"
            />
            {refLabel && (
              <text
                x={vbW - padR - 2}
                y={refY - 3}
                textAnchor="end"
                fill="#fbbf24"
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {refLabel}
              </text>
            )}
          </g>
        )}

        {/* Shaded area + data line */}
        {areaPts && <polygon points={areaPts} fill={color} fillOpacity="0.14" />}
        {coords.length > 1 && (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="1.8"
            strokeLinejoin="round"
            points={linePts}
          />
        )}
        {coords.length > 0 && hoverCoord === null && (
          <circle
            cx={coords[coords.length - 1][0]}
            cy={coords[coords.length - 1][1]}
            r="2.5"
            fill={color}
          />
        )}

        {/* Hover crosshair */}
        {hoverCoord && (
          <g>
            <line
              x1={hoverCoord[0]}
              x2={hoverCoord[0]}
              y1={padT}
              y2={padT + plotH}
              stroke="var(--ch-muted)"
              strokeOpacity="0.55"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <circle
              cx={hoverCoord[0]}
              cy={hoverCoord[1]}
              r="3.5"
              fill={color}
              stroke="var(--ch-bg)"
              strokeWidth="1.5"
            />
          </g>
        )}

        {/* Axes lines */}
        <line
          x1={padL}
          x2={padL}
          y1={padT}
          y2={padT + plotH}
          stroke="var(--ch-border)"
          strokeWidth="1"
        />
        <line
          x1={padL}
          x2={vbW - padR}
          y1={padT + plotH}
          y2={padT + plotH}
          stroke="var(--ch-border)"
          strokeWidth="1"
        />

        {/* X-axis time labels */}
        <text
          x={padL}
          y={vbH - 5}
          textAnchor="start"
          fill="var(--ch-muted)"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
        >
          {startLabel}
        </text>
        <text
          x={padL + plotW / 2}
          y={vbH - 5}
          textAnchor="middle"
          fill="var(--ch-muted)"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
        >
          {midLabel}
        </text>
        <text
          x={vbW - padR}
          y={vbH - 5}
          textAnchor="end"
          fill="var(--ch-fg)"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
        >
          Now
        </text>
      </svg>
    </div>
  );
}

/** Apollo Flashbang-style segmented capacity bar (AI/Compute, Reserved/Headroom hatched, Free). */
function SegmentedMemoryBar({
  title,
  subtitle,
  totalMb,
  segments,
}: {
  title: string;
  subtitle: string;
  totalMb: number;
  segments: { label: string; mb: number; color: string; hatched?: boolean }[];
}) {
  const safeTotal = Math.max(1, totalMb);
  const usedSum = segments.reduce((a, s) => a + Math.max(0, s.mb), 0);
  const freeMb = Math.max(0, safeTotal - usedSum);

  return (
    <div className="ch-card rounded-xl p-4 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm font-semibold">{title}</div>
        <div className="text-xs font-mono text-[var(--ch-muted)] tnum">
          {(safeTotal / 1024).toFixed(1)} GiB total · {(freeMb / 1024).toFixed(2)} GiB free ·{" "}
          {subtitle}
        </div>
      </div>

      {/* Multi-segment bar */}
      <div className="h-7 w-full rounded-lg ch-surface border ch-divider overflow-hidden flex">
        {segments
          .filter((s) => s.mb > 0)
          .map((s) => {
            const pct = Math.min(100, (s.mb / safeTotal) * 100);
            return (
              <div
                key={s.label}
                title={`${s.label}: ${(s.mb / 1024).toFixed(2)} GiB (${Math.round(s.mb)} MiB)`}
                style={{
                  width: `${pct}%`,
                  background: s.hatched
                    ? `repeating-linear-gradient(135deg, ${s.color} 0 4px, #3f4756 4px 8px)`
                    : s.color,
                }}
                className="h-full flex items-center justify-center overflow-hidden text-[10px] font-semibold text-zinc-950/90 px-1 transition-all duration-300"
              >
                {pct > 8 ? s.label : ""}
              </div>
            );
          })}
        {freeMb > 0 && (
          <div
            style={{ width: `${(freeMb / safeTotal) * 100}%` }}
            title={`Free: ${(freeMb / 1024).toFixed(2)} GiB`}
            className="h-full flex items-center justify-center text-[10px] font-mono text-[var(--ch-muted)]"
          >
            {(freeMb / safeTotal) * 100 > 10 ? "Free" : ""}
          </div>
        )}
      </div>

      {/* Legend */}
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono tnum">
        {segments
          .filter((s) => s.mb > 0)
          .map((s) => (
            <span key={s.label} className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-xs inline-block"
                style={{
                  background: s.hatched
                    ? `repeating-linear-gradient(135deg, ${s.color} 0 3px, #3f4756 3px 6px)`
                    : s.color,
                }}
              />
              {s.label} {(s.mb / 1024).toFixed(2)}G
            </span>
          ))}
        <span className="inline-flex items-center gap-1.5 text-[var(--ch-muted)]">
          <span className="h-2.5 w-2.5 rounded-xs border ch-divider inline-block" />
          Free {(freeMb / 1024).toFixed(2)}G
        </span>
      </div>
    </div>
  );
}

export function RigPage({
  hardware,
  liveGpus,
  liveHost,
  telemetryHistory,
  settings,
  systemStatus,
  onRescanHardware,
  onActivatePowerProfile,
  onGoToSettings,
}: RigPageProps) {
  const [showLogs, setShowLogs] = useState(false);
  const [rawLogs, setRawLogs] = useState<string>("");
  const [logFilter, setLogFilter] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const [rescanning, setRescanning] = useState(false);
  const [switchingPower, setSwitchingPower] = useState<string | null>(null);
  const logPreRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    if (!showLogs) return;
    const controller = new AbortController();
    setRawLogs("Connecting to /api/v1/router/logs/stream...\n");

    fetch("/api/v1/router/logs/stream", {
      signal: controller.signal,
      credentials: "same-origin",
    })
      .then(async (res) => {
        if (res.status === 401) {
          notifyAuthRequired();
          setRawLogs("Authentication required to stream router logs.\n");
          return;
        }
        if (!res.ok) {
          setRawLogs(`Failed to stream router logs: ${res.status} ${res.statusText}\n`);
          return;
        }
        if (!res.body) {
          setRawLogs(await res.text());
          return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        setRawLogs("");
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          setRawLogs((prev) => (prev + decoder.decode(value, { stream: true })).slice(-24000));
        }
      })
      .catch(() => {
        /* aborted */
      });

    return () => controller.abort();
  }, [showLogs]);

  const filteredLogText = useMemo(() => {
    const q = logFilter.trim().toLowerCase();
    if (!q) return rawLogs;
    return rawLogs
      .split("\n")
      .filter((line) => line.toLowerCase().includes(q))
      .join("\n");
  }, [rawLogs, logFilter]);

  useEffect(() => {
    if (showLogs && autoScroll && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [filteredLogText, showLogs, autoScroll]);

  const gpus = hardware?.gpus ?? [];
  const totalPowerW = gpus.reduce((a, g) => a + (liveGpus[g.gpu_uuid]?.power_w ?? 0), 0);
  const totalCapW = gpus.reduce(
    (a, g) => a + (liveGpus[g.gpu_uuid]?.power_limit_w ?? g.power_default_w ?? 0),
    0,
  );
  const ramTotal = liveHost?.ram_total_mib ?? hardware?.host_memory.ram_total_mib ?? 0;
  const ramUsed =
    liveHost?.ram_used_mib ??
    (hardware ? Math.max(0, hardware.host_memory.ram_total_mib - hardware.host_memory.ram_available_mib) : 0);
  const powerEnabled = Boolean(settings.power_enabled || systemStatus?.power_enabled);

  type HardwareCheckStatus = "ok" | "failing" | "unknown";
  const hardwareChecks: { label: string; status: HardwareCheckStatus; detail: string }[] = [];
  if (hardware) {
    const readiness = hardware.runtime_readiness;
    if (gpus.length >= 2) {
      if (hardware.os_name === "Linux") {
        hardwareChecks.push({
          label: "Kernel P2P unlock",
          status:
            readiness?.kernel_p2p_unlocked === true
              ? "ok"
              : readiness?.kernel_p2p_unlocked === false
                ? "failing"
                : "unknown",
          detail: readiness?.kernel_module_type
            ? `${readiness.kernel_module_type} kernel modules`
            : "kernel_p2p_unlocked unknown",
        });
      }
      const okLinks = hardware.p2p_links.filter((l) => l.status === "ok").length;
      hardwareChecks.push({
        label: "P2P links",
        status: hardware.p2p_ready ? "ok" : "failing",
        detail:
          hardware.p2p_links.length > 0
            ? `${okLinks}/${hardware.p2p_links.length} links ok`
            : "no P2P links reported",
      });
    }
    for (const g of gpus) {
      if (g.bar1_total_mib != null && g.bar1_total_mib > 0) {
        hardwareChecks.push({
          label: `ReBAR · ${g.pool} (${g.pci_bus_id})`,
          status: g.rebar_enabled === true ? "ok" : g.rebar_enabled === false ? "failing" : "unknown",
          detail: `BAR1 ${(g.bar1_total_mib / 1024).toFixed(0)} GiB`,
        });
      }
    }
    if (hardware.os_name === "Linux") {
      const reported = gpus.filter((g) => g.persistence_mode != null);
      hardwareChecks.push({
        label: "Persistence mode",
        status:
          reported.length > 0 && reported.every((g) => g.persistence_mode)
            ? "ok"
            : reported.some((g) => !g.persistence_mode)
              ? "failing"
              : "unknown",
        detail:
          reported.length > 0
            ? `${reported.filter((g) => g.persistence_mode).length}/${reported.length} GPUs enabled`
            : "persistence mode unknown",
      });
      hardwareChecks.push({
        label: "Memlock",
        status: readiness?.memlock_unlimited
          ? "ok"
          : readiness?.memlock_limit_mib != null && readiness.memlock_limit_mib >= 1024
            ? "ok"
            : readiness?.memlock_limit_mib != null
              ? "failing"
              : "unknown",
        detail: readiness?.memlock_unlimited
          ? "unlimited"
          : readiness?.memlock_limit_mib != null
            ? `${readiness.memlock_limit_mib} MiB`
            : "memlock limit unknown",
      });
    }
  }

  const seriesFor = (gpuUuid: string, fn: (g: LiveGpuTelemetry) => number) => {
    const vals = telemetryHistory
      .map((snap) => snap.gpus[gpuUuid])
      .filter((g): g is LiveGpuTelemetry => Boolean(g))
      .map(fn);
    if (vals.length === 0 && liveGpus[gpuUuid]) {
      return [fn(liveGpus[gpuUuid])];
    }
    return vals;
  };

  const handleRescan = async () => {
    setRescanning(true);
    try {
      await onRescanHardware();
    } finally {
      setRescanning(false);
    }
  };

  const handlePowerClick = async (profileId: string) => {
    if (!onActivatePowerProfile) return;
    setSwitchingPower(profileId);
    try {
      await onActivatePowerProfile(profileId);
    } finally {
      setSwitchingPower(null);
    }
  };

  return (
    <div className="space-y-5 text-xs">
      {/* Header + Apollo-style Power Profile Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Rig Monitor</h1>
          <p className="text-[var(--ch-muted)]">
            Segmented VRAM &amp; host RAM map, interactive live telemetry charts (hover to inspect),
            and streaming router logs
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2 rounded-xl border ch-divider ch-card px-3 py-1.5 tnum">
            <Zap className="h-3.5 w-3.5" style={{ color: "var(--ch-accent)" }} />
            <span className="font-mono">
              Rig: {Math.round(totalPowerW)}W / {Math.round(totalCapW)}W
            </span>
            <span className="text-[var(--ch-border)]">|</span>
            {powerEnabled ? (
              settings.power_profiles.map((prof) => {
                const isActive = settings.active_power_profile === prof.id;
                return (
                  <button
                    key={prof.id}
                    type="button"
                    disabled={switchingPower !== null}
                    onClick={() => handlePowerClick(prof.id)}
                    className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                      isActive ? "ch-btn-primary" : "ch-btn"
                    }`}
                  >
                    {prof.label}
                  </button>
                );
              })
            ) : (
              <button
                type="button"
                onClick={onGoToSettings}
                className="rounded-md px-2 py-0.5 text-[11px] ch-btn text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
                title="Power capping is currently telemetry-only; click to configure in Settings"
              >
                Power Caps →
              </button>
            )}
          </div>

          <button
            type="button"
            disabled={rescanning}
            onClick={handleRescan}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ch-btn"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${rescanning ? "animate-spin" : ""}`} />
            Rescan
          </button>
        </div>
      </div>

      {/* Hardware status strip: applicability-gated, read-only from the probed profile */}
      {hardwareChecks.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[var(--ch-muted)]">Hardware:</span>
          {hardwareChecks.map((check) => (
            <span
              key={check.label}
              title={check.detail}
              className={`inline-flex items-center gap-1.5 rounded px-2 py-0.5 font-mono text-[10px] ${
                check.status === "ok"
                  ? "ch-pill-ok"
                  : check.status === "failing"
                    ? "ch-pill-err"
                    : "ch-surface text-[var(--ch-muted)]"
              }`}
            >
              {check.status === "ok" ? (
                <Check className="h-3 w-3" />
              ) : check.status === "failing" ? (
                <AlertTriangle className="h-3 w-3" />
              ) : null}
              {check.label}
              <span className="opacity-80">
                {check.status === "ok" ? "OK" : check.status === "failing" ? "Deferred / failing" : "Unknown"}
              </span>
            </span>
          ))}
        </div>
      )}

      {/* Hardware Drift Warning */}
      {systemStatus?.boot_drift?.drifted && (() => {
        const rawAffected = systemStatus.boot_drift.affected_configs;
        const affectedConfigIds = Array.isArray(rawAffected)
          ? rawAffected
          : rawAffected && typeof rawAffected === "object"
            ? Object.keys(rawAffected)
            : [];
        const drvChange = systemStatus.boot_drift.driver_changed;
        return (
          <div className="ch-card rounded-xl p-4 flex flex-wrap items-center justify-between gap-3 text-xs ch-pill-warn">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold">Hardware Drift Detected</div>
                <div>
                  {Array.isArray(drvChange) && (
                    <span>
                      Driver changed:{" "}
                      <code>
                        {drvChange[0] ?? "unknown"} → {drvChange[1] ?? "unknown"}
                      </code>
                      .{" "}
                    </span>
                  )}
                  Affected configs: <code>{affectedConfigIds.join(", ") || "none"}</code>.
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={handleRescan}
              disabled={rescanning}
              className="px-3 py-1.5 rounded-lg ch-btn font-medium"
            >
              Rescan Hardware
            </button>
          </div>
        );
      })()}

      {/* Apollo Flashbang-style Segmented Memory Capacity Bars */}
      <div className="space-y-3">
        {gpus.length === 0 ? (
          <div className="ch-card rounded-xl p-8 text-center text-[var(--ch-muted)]">
            No NVIDIA GPUs reported by <code>pynvml</code>.
          </div>
        ) : (
          gpus.map((g) => {
            const live = liveGpus[g.gpu_uuid];
            const usedMib = live?.vram_used_mib ?? 0;
            const headroomMib = g.reserved_headroom_mib ?? (g.display_attached ? 1024 : 256);
            const activeMib = Math.max(0, usedMib);
            const reservedExtra = Math.max(0, headroomMib - (g.display_attached ? 0 : 0));
            const capReserved = Math.min(reservedExtra, Math.max(0, g.vram_total_mib - activeMib));

            return (
              <SegmentedMemoryBar
                key={g.gpu_uuid}
                title={`GPU ${g.index} · ${g.name.replace("NVIDIA GeForce ", "")} (${g.display_attached ? "Display" : "Headless"})`}
                subtitle={`PCI ${g.pci_bus_id} · ${g.sm_arch}${g.pcie_gen ? ` · Gen${g.pcie_gen} x${g.pcie_width ?? "?"}` : ""}${g.bar1_total_mib ? ` · BAR1 ${(g.bar1_total_mib / 1024).toFixed(0)}G` : ""}`}
                totalMb={g.vram_total_mib}
                segments={[
                  { label: "Active VRAM", mb: activeMib, color: "#38bdf8" },
                  {
                    label: g.display_attached ? "Display Headroom" : "Reserved Headroom",
                    mb: capReserved,
                    color: "#8b95a7",
                    hatched: true,
                  },
                ]}
              />
            );
          })
        )}

        {ramTotal > 0 && (
          <SegmentedMemoryBar
            title={`System Host RAM${hardware?.cpu ? ` · ${hardware.cpu.logical_cores}T CPU` : ""}${liveHost?.cpu_pct != null ? ` (${liveHost.cpu_pct.toFixed(1)}%)` : ""}`}
            subtitle={hardware?.cpu?.model_name || "Host memory"}
            totalMb={ramTotal}
            segments={[{ label: "Active / Cached", mb: ramUsed, color: "#34d399" }]}
          />
        )}
      </div>

      {/* Live Rolling Telemetry Charts per GPU */}
      {gpus.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-2">
          {gpus.map((g) => {
            const live = liveGpus[g.gpu_uuid];
            const powerCap = live?.power_limit_w ?? g.power_default_w ?? 350;
            const totalVramGib = g.vram_total_mib / 1024;
            const usableVramGib = g.vram_usable_mib / 1024;
            const throttleReasons = decodeThrottleReasons(live?.throttle_mask);

            return (
              <div key={g.gpu_uuid} className="ch-card rounded-xl p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-sm">
                    <Gauge className="h-4 w-4" style={{ color: "var(--ch-accent)" }} />
                    GPU {g.index} Live Telemetry
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--ch-muted)] tnum">
                    <span>{g.sm_arch}</span>
                    {g.mem_max_clock_mhz ? (
                      <>
                        <span>·</span>
                        <span>Mem {g.mem_max_clock_mhz} MHz</span>
                      </>
                    ) : null}
                    {live?.fan_pct != null && (
                      <>
                        <span>·</span>
                        <span>Fan {Math.round(live.fan_pct)}%</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <MetricChart
                    label="Core Temperature"
                    values={seriesFor(g.gpu_uuid, (x) => x.temp_c ?? 0)}
                    maxVal={90}
                    color="#f59e0b"
                    unit="°C"
                    refLine={settings.temp_crit_c}
                    refLabel={`crit ${settings.temp_crit_c}°`}
                  />
                  <MetricChart
                    label="Power Draw"
                    values={seriesFor(g.gpu_uuid, (x) => x.power_w ?? 0)}
                    maxVal={Math.max(360, Math.ceil(powerCap / 50) * 50 + 50)}
                    color="#10b981"
                    unit="W"
                    decimals={1}
                    refLine={powerCap}
                    refLabel={`cap ${Math.round(powerCap)}W`}
                  />
                  <MetricChart
                    label="VRAM Usage"
                    values={seriesFor(g.gpu_uuid, (x) => (x.vram_used_mib ?? 0) / 1024)}
                    maxVal={Math.ceil(totalVramGib)}
                    color="#38bdf8"
                    unit="GiB"
                    decimals={1}
                    refLine={usableVramGib}
                    refLabel={`usable ${usableVramGib.toFixed(0)}G`}
                  />
                  <MetricChart
                    label="Fan Speed"
                    values={seriesFor(g.gpu_uuid, (x) => x.fan_pct ?? 0)}
                    maxVal={100}
                    color="#a78bfa"
                    unit="%"
                  />
                </div>

                {/* Throttle reasons */}
                <div className="flex items-center gap-1.5 flex-wrap pt-1">
                  <Flame className="h-3.5 w-3.5 text-[var(--ch-muted)]" />
                  <span className="text-[11px] text-[var(--ch-muted)] mr-1">Throttle:</span>
                  {throttleReasons.map((r) => (
                    <span
                      key={r}
                      className={`rounded px-2 py-0.5 font-mono text-[10px] ${
                        r.includes("thermal")
                          ? "ch-pill-err"
                          : r === "gpu_idle" || r === "none"
                            ? "ch-surface text-[var(--ch-muted)]"
                            : "ch-pill-warn"
                      }`}
                    >
                      {r}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Collapsible Live Router / Engine Log Tailer (Apollo-style) */}
      <div className="ch-card rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Terminal className="h-4 w-4 text-[var(--ch-muted)]" /> Live Inference API &amp; Engine Logs
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {showLogs && (
              <>
                <div className="relative">
                  <Search className="h-3 w-3 text-[var(--ch-muted)] absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    value={logFilter}
                    onChange={(e) => setLogFilter(e.target.value)}
                    placeholder="Filter logs…"
                    className="rounded-lg ch-btn pl-6 pr-2 py-1 text-[11px] w-40"
                  />
                </div>
                <label className="inline-flex items-center gap-1.5 text-[11px] text-[var(--ch-muted)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoScroll}
                    onChange={(e) => setAutoScroll(e.target.checked)}
                    style={{ accentColor: "var(--ch-accent)" }}
                  />
                  Auto-scroll
                </label>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(filteredLogText);
                      setCopiedLogs(true);
                      window.setTimeout(() => setCopiedLogs(false), 1500);
                    } catch {
                      /* ignore */
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] ch-btn"
                >
                  {copiedLogs ? (
                    <Check className="h-3 w-3" style={{ color: "var(--ch-success)" }} />
                  ) : (
                    <Copy className="h-3 w-3" />
                  )}
                  Copy
                </button>
              </>
            )}
            <button
              type="button"
              onClick={() => setShowLogs((s) => !s)}
              className="rounded-lg px-3 py-1 text-xs ch-btn"
            >
              {showLogs ? "Hide Logs" : "Stream Logs"}
            </button>
          </div>
        </div>
        {showLogs && (
          <pre
            ref={logPreRef}
            className="max-h-72 overflow-y-auto rounded-lg ch-surface p-3 text-[11px] font-mono leading-relaxed text-[var(--ch-muted)]"
          >
            {filteredLogText || "Waiting for router log output..."}
          </pre>
        )}
      </div>
    </div>
  );
}
