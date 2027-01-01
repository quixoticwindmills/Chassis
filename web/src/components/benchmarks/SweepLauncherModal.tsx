import { Modal } from "../Modal";
import type { RunConfig } from "../../types/chassis";

export interface SweepLauncherModalProps {
  configs: RunConfig[];
  sweepConfigId: string;
  sweepMode: "target_ctx" | "speed_floor" | "probe";
  sweepSpeedFloorTps: string;
  sweepProfile: string;
  onSweepConfigIdChange: (v: string) => void;
  onSweepModeChange: (v: "target_ctx" | "speed_floor" | "probe") => void;
  onSweepSpeedFloorChange: (v: string) => void;
  onSweepProfileChange: (v: string) => void;
  onClose: () => void;
  onStartSweep: () => void | Promise<void>;
}

export function SweepLauncherModal({ configs, sweepConfigId, sweepMode, sweepSpeedFloorTps, sweepProfile, onSweepConfigIdChange, onSweepModeChange, onSweepSpeedFloorChange, onSweepProfileChange, onClose, onStartSweep }: SweepLauncherModalProps) {
  return (
    <Modal title="Launch Pause-Isolated Sweep" maxWidthClass="max-w-md" onClose={onClose} contentClassName="rounded-xl border ch-divider p-5 space-y-4 text-xs" contentStyle={{ backgroundColor: "var(--ch-bg)" }}>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Config</span>
              <select
                value={sweepConfigId}
                onChange={(e) => onSweepConfigIdChange(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                {configs.map((s) => (
                  <option key={s.config_id} value={s.config_id}>
                    {s.display_name || s.config_id}
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Mode</span>
              <select
                value={sweepMode}
                onChange={(e) =>
                  onSweepModeChange(e.target.value as "target_ctx" | "speed_floor" | "probe")
                }
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="target_ctx">target_ctx (optimize speed at fixed context)</option>
                <option value="speed_floor">speed_floor (max context above tok/s floor)</option>
                <option value="probe">probe (binary-search max usable context &amp; calibrate)</option>
              </select>
            </label>
            {sweepMode === "speed_floor" && (
              <label className="block space-y-1">
                <span className="text-[var(--ch-muted)]">Speed Floor (decode tok/s)</span>
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={sweepSpeedFloorTps}
                  onChange={(e) => onSweepSpeedFloorChange(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              </label>
            )}
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Profile</span>
              <select
                value={sweepProfile}
                onChange={(e) => onSweepProfileChange(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="quick">quick (1–3 min · smoke &amp; calibration)</option>
                <option value="reasonable">reasonable (8–15 min · standard tuning)</option>
                <option value="exhaustive">exhaustive (30–90+ min · full matrix)</option>
              </select>
            </label>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => onClose()}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void onStartSweep()}
                className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
              >
                Start Sweep
              </button>
            </div>
    </Modal>
  );
}
