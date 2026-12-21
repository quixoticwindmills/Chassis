import { Pause, Play, RefreshCw, X } from "lucide-react";
import type { RolesConfig, RouterStatus, SlotConfig } from "../types/chassis";

interface ServingDrawerProps {
  open: boolean;
  routerStatus: RouterStatus | null;
  roles: RolesConfig | null;
  slots: SlotConfig[];
  onClose: () => void;
  onApplyConfig: (force: boolean) => void;
  onPauseAll: () => void;
  onResumeAll: () => void;
  onStopSlot: (slotId: string) => void;
}

export function ServingDrawer({
  open,
  routerStatus,
  roles,
  slots,
  onClose,
  onApplyConfig,
  onPauseAll,
  onResumeAll,
  onStopSlot,
}: ServingDrawerProps) {
  if (!open) return null;

  const modelStates = routerStatus?.live.model_states ?? {};
  const runningEntries = Object.entries(modelStates).filter(
    ([, st]) => st === "ready" || st === "starting" || st === "running",
  );
  const activeModeLabel =
    roles?.modes[roles.active_mode]?.label ?? roles?.active_mode ?? "Default";

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end"
      style={{ backgroundColor: "rgba(0,0,0,0.42)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-sm h-full overflow-y-auto border-l ch-divider p-5 flex flex-col gap-5"
        style={{ backgroundColor: "var(--ch-bg)" }}
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="font-semibold text-base">Serving Plane</h2>
            <div className="text-xs text-[var(--ch-muted)] mt-0.5">
              llama-swap ({routerStatus?.process.listen_addr ?? "127.0.0.1:8080"}) ·{" "}
              {activeModeLabel}
            </div>
          </div>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg ch-btn">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Router Health & In-Flight */}
        <div className="ch-card rounded-xl p-3.5 text-xs space-y-2 tnum">
          <div className="flex items-center justify-between">
            <span className="text-[var(--ch-muted)]">Router SSE</span>
            <span
              className={`px-2 py-0.5 rounded-full font-medium ${
                routerStatus?.live.connected ? "ch-pill-ok" : "ch-pill-warn"
              }`}
            >
              {routerStatus?.live.connected ? "Connected" : "Disconnected"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[var(--ch-muted)]">In-Flight Requests</span>
            <span className="font-mono font-semibold">
              {routerStatus?.live.in_flight_requests ?? 0}
            </span>
          </div>
          <div className="flex items-center gap-2 pt-2 border-t ch-divider">
            <button
              type="button"
              onClick={onPauseAll}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Pause className="w-3.5 h-3.5" />
              Pause Router
            </button>
            <button
              type="button"
              onClick={onResumeAll}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn"
            >
              <Play className="w-3.5 h-3.5" />
              Resume
            </button>
          </div>
        </div>

        {/* Staged Router Config */}
        {routerStatus?.pending_staged && (
          <div className="p-3.5 rounded-xl ch-pill-warn text-xs space-y-2.5">
            <div className="font-semibold">Staged router edits pending</div>
            <p className="opacity-90">
              Validated edits are waiting in <code>llama-swap.pending.yaml</code> until in-flight
              streams finish.
            </p>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => onApplyConfig(false)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg ch-btn-primary font-medium"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Apply Now
              </button>
              <button
                type="button"
                onClick={() => onApplyConfig(true)}
                className="px-2.5 py-1.5 rounded-lg ch-btn"
              >
                Force
              </button>
            </div>
          </div>
        )}

        {/* Active Slots */}
        <div className="space-y-2.5 text-xs">
          <div className="font-medium text-[var(--ch-muted)]">
            Active Slots ({runningEntries.length})
          </div>
          {runningEntries.length === 0 ? (
            <div className="ch-surface rounded-xl p-4 text-center text-[var(--ch-muted)]">
              No slots currently loaded in VRAM.
            </div>
          ) : (
            runningEntries.map(([slotId, st]) => {
              const slot = slots.find((s) => s.slot_id === slotId);
              return (
                <div
                  key={slotId}
                  className="ch-card rounded-xl p-3 flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-semibold truncate">{slot?.display_name || slotId}</div>
                    <div className="text-[var(--ch-muted)] font-mono">
                      {st} · {slot?.placement.gpus.map((g) => g.pool).join("+") || "—"}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onStopSlot(slotId)}
                    className="px-2.5 py-1 rounded-lg ch-btn-running shrink-0"
                  >
                    Pause
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
