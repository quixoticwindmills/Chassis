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
import { useTelemetryMetrics } from "../api/useTelemetryStream";
import { MetricChart, SegmentedMemoryBar, decodeThrottleReasons } from "../components/rig/TelemetryCharts";
import { HardwareDriftBanner } from "../components/HardwareDriftBanner";
import type {
  HardwareProfile,
  LiveGpuTelemetry,
  SettingsConfig,
  SystemStatus,
} from "../types/chassis";

interface RigPageProps {
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  systemStatus: SystemStatus | null;
  onRescanHardware: () => Promise<void>;
  onActivatePowerProfile?: (profileId: string) => Promise<void>;
  onGoToSettings: () => void;
  onToast?: (msg: string) => void;
}

export function RigPage({
  hardware,
  settings,
  systemStatus,
  onRescanHardware,
  onActivatePowerProfile,
  onGoToSettings,
  onToast,
}: RigPageProps) {
  const { host: liveHost, gpus: liveGpus, history: telemetryHistory } = useTelemetryMetrics();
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
  const powerEnabled = Boolean(systemStatus?.power_enabled);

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
          detail: `BAR1 ${(g.bar1_total_mib / 1024).toFixed(0)} GB`,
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

      <HardwareDriftBanner systemStatus={systemStatus} onRescanHardware={handleRescan} onToast={onToast} rescanning={rescanning} showFallbackNote={false} />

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
            const reservedExtra = Math.max(0, headroomMib);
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
                    unit="GB"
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