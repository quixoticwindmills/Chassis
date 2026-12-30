import type { Dispatch, SetStateAction } from "react";
import type { HardwareProfile, RunConfig, SettingsConfig } from "../../types/chassis";

export interface SystemAndSchedulingSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
}

export function SystemAndSchedulingSection({
  draft,
  setDraft,
  hardware,
  settings,
}: SystemAndSchedulingSectionProps) {
  const powerDisabled = !settings.power_enabled;
  const gpus = hardware?.gpus ?? [];
  const bwrapUnsupported = hardware?.runtime_readiness?.bwrap_available === false;

  return (
    <div className="space-y-3.5">
      <div className={`space-y-3 ${powerDisabled ? "opacity-50" : ""}`}>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--ch-muted)]">Power Profile</span>
          {powerDisabled && <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">Disabled in Settings</span>}
        </div>
        <select
          value={draft.power_profile ?? ""}
          disabled={powerDisabled}
          onChange={(event) => setDraft({ ...draft, power_profile: event.target.value || null })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn disabled:cursor-not-allowed"
        >
          <option value="">Use rig default</option>
          {settings.power_profiles.map((profile) => (
            <option key={profile.id} value={profile.id}>{profile.label}</option>
          ))}
        </select>

        <div className="space-y-1.5">
          <span className="text-[var(--ch-muted)]">Per-GPU Power Limits (W)</span>
          {gpus.length === 0 ? (
            <div className="text-[var(--ch-muted)]">No GPUs detected</div>
          ) : (
            <div className="grid grid-cols-2 gap-3">
              {gpus.map((gpu) => (
                <label key={gpu.pci_bus_id} className="space-y-1">
                  <span className="text-[var(--ch-muted)]">{gpu.pool} · {gpu.name}</span>
                  <input
                    type="number"
                    min={0}
                    step={1}
                    placeholder="Profile default"
                    disabled={powerDisabled}
                    value={draft.power_limits_w[gpu.pci_bus_id] ?? ""}
                    onChange={(event) =>
                      setDraft((previous) => {
                        if (!previous) return previous;
                        const limits = { ...previous.power_limits_w };
                        const value = Number(event.target.value);
                        if (!event.target.value || value === 0) delete limits[gpu.pci_bus_id];
                        else limits[gpu.pci_bus_id] = value;
                        return { ...previous, power_limits_w: limits };
                      })
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono disabled:cursor-not-allowed"
                  />
                </label>
              ))}
            </div>
          )}
          <p className="text-[var(--ch-muted)]">
            Custom limits override the selected power profile. Leave empty or 0 to clear.
          </p>
        </div>
      </div>

      <label className="block space-y-1 pt-1 border-t ch-divider">
        <span className="text-[var(--ch-muted)]">Idle TTL (seconds)</span>
        <input
          type="number"
          min={0}
          step={60}
          value={draft.scheduling.ttl_seconds}
          onChange={(event) =>
            setDraft({
              ...draft,
              scheduling: {
                ...draft.scheduling,
                ttl_seconds: Math.max(0, Number(event.target.value)),
              },
            })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        />
      </label>

      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)] flex items-center justify-between gap-2">
          <span>Sandbox Profile</span>
          {bwrapUnsupported && (
            <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">bwrap unavailable</span>
          )}
        </span>
        <select
          value={draft.sandbox_profile}
          onChange={(event) =>
            setDraft({
              ...draft,
              sandbox_profile: event.target.value as RunConfig["sandbox_profile"],
            })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        >
          <option value="direct">Direct (systemd / Job Object)</option>
          <option value="linux_bwrap_offline" disabled={bwrapUnsupported}>
            Linux bwrap (--unshare-net){bwrapUnsupported ? " — unavailable" : ""}
          </option>
        </select>
      </label>
    </div>
  );
}
