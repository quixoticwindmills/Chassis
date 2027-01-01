import { useState } from "react";

/** Decode NVML clocksEventReasons / throttle bitmask into readable Apollo-style badges. */
export function decodeThrottleReasons(mask: number | undefined): string[] {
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
export function MetricChart({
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
  const spanSec = Math.max(1, xCount - 1);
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
  const hoverAgoSec = clampedHover !== null ? Math.max(0, values.length - 1 - clampedHover) : 0;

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
export function SegmentedMemoryBar({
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
          {(safeTotal / 1024).toFixed(1)} GB total · {(freeMb / 1024).toFixed(2)} GB free ·{" "}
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
                title={`${s.label}: ${(s.mb / 1024).toFixed(2)} GB (${Math.round(s.mb)} MiB)`}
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
            title={`Free: ${(freeMb / 1024).toFixed(2)} GB`}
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

