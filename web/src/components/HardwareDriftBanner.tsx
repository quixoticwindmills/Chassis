import { useState } from "react";
import { AlertTriangle } from "lucide-react";
import { api } from "../api/client";
import type { SystemStatus } from "../types/chassis";

export interface HardwareDriftBannerProps {
  systemStatus: SystemStatus | null;
  onRescanHardware: () => void | Promise<void>;
  onToast?: (msg: string) => void;
  rescanning?: boolean;
  showFallbackNote?: boolean;
}

export function HardwareDriftBanner({
  systemStatus,
  onRescanHardware,
  onToast,
  rescanning = false,
  showFallbackNote = true,
}: HardwareDriftBannerProps) {
  const [busyConfigId, setBusyConfigId] = useState<string | null>(null);
  if (!systemStatus?.boot_drift?.drifted) return null;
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
            {showFallbackNote && " Using conservative fallback capacities until recalibrated."}
          </div>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {affectedConfigIds.map((sid) => (
          <button
            key={sid}
            type="button"
            disabled={busyConfigId === sid}
            onClick={async () => {
              setBusyConfigId(sid);
              try {
                const res = await api.recalibrateConfig(sid);
                onToast?.(`Queued recalibration for ${sid} (${res.run_id})`);
              } catch (err) {
                onToast?.(`Recalibration failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setBusyConfigId((cur) => (cur === sid ? null : cur));
              }
            }}
            className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium disabled:opacity-60"
          >
            {busyConfigId === sid ? "Queueing…" : `Recalibrate ${sid}`}
          </button>
        ))}
        <button
          type="button"
          onClick={() => void onRescanHardware()}
          disabled={rescanning}
          className="px-3 py-1.5 rounded-lg ch-btn font-medium"
        >
          Rescan Hardware
        </button>
      </div>
    </div>
  );
}
