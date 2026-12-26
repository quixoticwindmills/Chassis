import { useEffect, useState } from "react";
import { AlertTriangle, RefreshCw, SlidersHorizontal, Terminal, Zap } from "lucide-react";
import { authHeaders, notifyAuthRequired } from "../api/client";
import type {
  HardwareProfile,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  RolesConfig,
  SettingsConfig,
  SystemStatus,
} from "../types/chassis";
import { fmtGiB, tempColor, tempLabel } from "../utils/format";

interface RigPageProps {
  hardware: HardwareProfile | null;
  liveGpus: Record<string, LiveGpuTelemetry>;
  liveHost: LiveHostTelemetry | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  systemStatus: SystemStatus | null;
  onRescanHardware: () => Promise<void>;
  onActivateMode?: (modeId: string) => void;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
  onGoToSettings: () => void;
}

export function RigPage({
  hardware,
  liveGpus,
  liveHost,
  settings,
  roles,
  systemStatus,
  onRescanHardware,
  onGoToSettings,
}: RigPageProps) {
  const [showLogs, setShowLogs] = useState(false);
  const [logs, setLogs] = useState<string>("");
  const [rescanning, setRescanning] = useState(false);

  useEffect(() => {
    if (!showLogs) return;
    const controller = new AbortController();
    setLogs("Connecting to /api/v1/router/logs/stream...\n");

    fetch("/api/v1/router/logs/stream", {
      signal: controller.signal,
      headers: authHeaders(),
    })
      .then(async (res) => {
        if (res.status === 401) {
          notifyAuthRequired();
          setLogs("Authentication required to stream router logs.\n");
          return;
        }
        if (!res.ok) {
          setLogs(`Failed to stream router logs: ${res.status} ${res.statusText}\n`);
          return;
        }
        if (!res.body) {
          setLogs(await res.text());
          return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        setLogs("");
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          setLogs((prev) => (prev + decoder.decode(value, { stream: true })).slice(-12000));
        }
      })
      .catch(() => {
        // aborted on toggle/unmount
      });

    return () => controller.abort();
  }, [showLogs]);

  const gpus = hardware?.gpus ?? [];
  const totalVram = gpus.reduce((a, g) => a + g.vram_total_mib, 0);
  const usedVram = gpus.reduce((a, g) => a + (liveGpus[g.gpu_uuid]?.vram_used_mib ?? 0), 0);
  const totalPower = gpus.reduce((a, g) => a + (liveGpus[g.gpu_uuid]?.power_w ?? 0), 0);
  const ramTotal = liveHost?.ram_total_mib ?? hardware?.host_memory.ram_total_mib ?? 0;
  const ramUsed =
    liveHost?.ram_used_mib ??
    (hardware ? Math.max(0, hardware.host_memory.ram_total_mib - hardware.host_memory.ram_available_mib) : 0);
  const compactMode = gpus.length > 4;
  const powerEnabled = Boolean(settings.power_enabled || systemStatus?.power_enabled);
  const activeModeLabel =
    (roles && roles.modes[roles.active_mode]?.label) || roles?.active_mode || "Default";
  const activePowerProfileLabel =
    settings.power_profiles.find((p) => p.id === settings.active_power_profile)?.label ||
    settings.active_power_profile ||
    "Default";

  const handleRescan = async () => {
    setRescanning(true);
    try {
      await onRescanHardware();
    } finally {
      setRescanning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Rig Hardware</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            {gpus.length} GPU{gpus.length === 1 ? "" : "s"} ·{" "}
            {hardware?.p2p_ready ? "P2P Ready" : "P2P Auto-Gated / Single GPU"} · Thermal scale:{" "}
            <span style={{ color: "var(--ch-success)" }}>&lt;{settings.temp_warn_c}°C</span> /{" "}
            <span style={{ color: "var(--ch-warn)" }}>
              {settings.temp_warn_c}–{settings.temp_crit_c - 1}°C
            </span>{" "}
            / <span style={{ color: "var(--ch-err)" }}>≥{settings.temp_crit_c}°C</span>
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setShowLogs((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ch-btn"
          >
            <Terminal className="w-3.5 h-3.5" />
            {showLogs ? "Hide Logs" : "Live Logs"}
          </button>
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

      {/* Hardware Drift Warning */}
      {systemStatus?.boot_drift?.drifted && (() => {
        const rawAffected = systemStatus.boot_drift.affected_slots;
        const affectedSlotIds = Array.isArray(rawAffected)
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
                  Affected slots: <code>{affectedSlotIds.join(", ") || "none"}</code>.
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

      {/* Compact Runtime Controls Summary (live switchers consolidated in Serving Plane drawer) */}
      <div className="ch-card rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          <div className="inline-flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-[var(--ch-muted)]" />
            <span className="text-[var(--ch-muted)]">Mode:</span>
            <span className="font-semibold">{activeModeLabel}</span>
          </div>
          <div className="inline-flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-[var(--ch-accent)]" />
            <span className="text-[var(--ch-muted)]">Power:</span>
            <span className="font-semibold">
              {powerEnabled ? activePowerProfileLabel : "Telemetry only"}
            </span>
          </div>
          <span className="text-[var(--ch-muted)]">
            Live Rig Mode, Power Profile, Router &amp; Background Job controls are in the{" "}
            <strong className="text-[var(--ch-fg)]">Serving Plane</strong> drawer (header status
            pill).
          </span>
        </div>
        {!powerEnabled && (
          <button
            type="button"
            onClick={onGoToSettings}
            className="px-2.5 py-1.5 rounded-lg ch-btn shrink-0"
          >
            Configure Power in Settings →
          </button>
        )}
      </div>

      {/* Aggregate Telemetry Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs tnum">
        <div className="ch-card rounded-xl p-4">
          <div className="text-[var(--ch-muted)]">Total VRAM Pool</div>
          <div className="text-lg font-semibold font-mono mt-1">
            {fmtGiB(usedVram)} / {fmtGiB(totalVram)} GB
          </div>
        </div>
        <div className="ch-card rounded-xl p-4">
          <div className="text-[var(--ch-muted)]">Host System RAM</div>
          <div className="text-lg font-semibold font-mono mt-1">
            {fmtGiB(ramUsed)} / {fmtGiB(ramTotal)} GB
          </div>
        </div>
        <div className="ch-card rounded-xl p-4">
          <div className="text-[var(--ch-muted)]">Aggregate GPU Power</div>
          <div className="text-lg font-semibold font-mono mt-1">
            {Math.round(totalPower)} W
            {settings.power_psu_cap_w ? (
              <span className="text-xs font-normal text-[var(--ch-muted)]">
                {" "}
                / {settings.power_psu_cap_w}W cap
              </span>
            ) : null}
          </div>
        </div>
      </div>

      {/* Hardware-Adaptive 1..N GPU Cards */}
      {gpus.length === 0 ? (
        <div className="ch-card rounded-xl p-8 text-center text-xs text-[var(--ch-muted)]">
          No NVIDIA GPUs reported by <code>pynvml</code>.
        </div>
      ) : (
        <div
          className={`grid grid-cols-1 ${compactMode ? "sm:grid-cols-2 lg:grid-cols-4" : "md:grid-cols-2"} gap-3.5`}
        >
          {gpus.map((g) => {
            const live = liveGpus[g.gpu_uuid];
            const used = live?.vram_used_mib ?? 0;
            const pct = g.vram_total_mib > 0 ? Math.round((used / g.vram_total_mib) * 100) : 0;
            const temp = live?.temp_c;
            const tc = tempColor(temp, settings.temp_warn_c, settings.temp_crit_c);
            const pwr = live?.power_w;
            const cap = live?.power_limit_w ?? g.power_default_w;

            return (
              <div key={g.gpu_uuid} className="ch-card rounded-xl p-4 space-y-3 tnum">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="font-semibold truncate">
                      {g.pool.toUpperCase()} · {g.name}
                    </div>
                    <div className="text-xs font-mono text-[var(--ch-muted)] mt-0.5">
                      {g.sm_arch} · {g.pci_bus_id}
                      {g.display_attached ? " · Display" : " · Headless"}
                      {g.pcie_gen ? ` · PCIe Gen${g.pcie_gen}×${g.pcie_width ?? "?"}` : ""}
                      {g.rebar_enabled != null ? ` · ReBAR ${g.rebar_enabled ? "ON" : "OFF"}` : ""}
                      {g.numa_node != null ? ` · NUMA ${g.numa_node}` : ""}
                    </div>
                  </div>
                  <div className="text-right text-xs font-mono shrink-0">
                    <span
                      className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full font-semibold"
                      style={{
                        backgroundColor: `color-mix(in srgb, ${tc} 16%, transparent)`,
                        color: tc,
                      }}
                    >
                      <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: tc }} />
                      {temp != null ? `${temp}°C · ${tempLabel(temp, settings.temp_warn_c, settings.temp_crit_c)}` : "—"}
                    </span>
                    <div className="mt-1 text-[var(--ch-muted)]">
                      {pwr != null ? `${Math.round(pwr)}W` : "—"}
                      {cap != null ? ` / ${Math.round(cap)}W` : ""}
                    </div>
                  </div>
                </div>

                <div className="space-y-1 text-xs">
                  <div
                    className="h-2 rounded-full overflow-hidden"
                    style={{ backgroundColor: "var(--ch-surface)" }}
                  >
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{ width: `${pct}%`, backgroundColor: "var(--bar-weights)" }}
                    />
                  </div>
                  <div className="flex justify-between text-[var(--ch-muted)] font-mono">
                    <span>
                      {fmtGiB(used)} / {fmtGiB(g.vram_total_mib)} GB VRAM
                    </span>
                    <span>{pct}%</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Collapsible Live Router Logs */}
      {showLogs && (
        <div className="ch-card rounded-xl overflow-hidden">
          <div
            className="px-4 py-2.5 border-b ch-divider text-xs font-mono text-[var(--ch-muted)]"
            style={{ backgroundColor: "var(--ch-surface)" }}
          >
            GET /api/v1/router/logs/stream
          </div>
          <pre className="p-4 text-xs font-mono overflow-x-auto max-h-72 overflow-y-auto leading-relaxed text-[var(--ch-muted)]">
            {logs || "Waiting for router log output..."}
          </pre>
        </div>
      )}
    </div>
  );
}
