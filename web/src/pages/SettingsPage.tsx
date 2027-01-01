import { useEffect, useRef, useState } from "react";
import { AlertTriangle, Plus, Save, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type {
  AuditEvent,
  HardwareProfile,
  SettingsConfig,
  SystemStatus,
  ThemeId,
} from "../types/chassis";

interface SettingsPageProps {
  settings: SettingsConfig;
  hardware: HardwareProfile | null;
  systemStatus: SystemStatus | null;
  egressEvents: AuditEvent[];
  onSaveSettings: (next: SettingsConfig) => Promise<void>;
  onThemeChange: (theme: ThemeId) => void;
  onRescanHardware: () => Promise<void>;
  onOpenNetwork: () => void;
  onToast: (msg: string) => void;
}

export function SettingsPage({
  settings,
  hardware,
  systemStatus,
  egressEvents,
  onSaveSettings,
  onThemeChange,
  onRescanHardware,
  onOpenNetwork,
  onToast,
}: SettingsPageProps) {
  const [draft, setDraft] = useState<SettingsConfig>(settings);
  const [egressAllowlistDraft, setEgressAllowlistDraft] = useState(
    settings.egress_allowlist.join("\n"),
  );
  const [saving, setSaving] = useState(false);
  const [hfToken, setHfToken] = useState("");
  const [hfConfigured, setHfConfigured] = useState<boolean>(false);
  const [newRootPath, setNewRootPath] = useState("");
  const [rootBusy, setRootBusy] = useState(false);
  const draftRef = useRef<SettingsConfig>(settings);
  const egressRef = useRef(settings.egress_allowlist.join("\n"));
  draftRef.current = draft;
  egressRef.current = egressAllowlistDraft;
  const prevSettingsRef = useRef<SettingsConfig>(settings);

  useEffect(() => {
    const prev = prevSettingsRef.current;
    const isDirty =
      JSON.stringify(draftRef.current) !== JSON.stringify(prev) ||
      egressRef.current !== prev.egress_allowlist.join("\n");
    const onlyThemeChanged =
      prev.ui_theme !== settings.ui_theme &&
      JSON.stringify({ ...prev, ui_theme: settings.ui_theme }) === JSON.stringify(settings);
    if (!isDirty) {
      setDraft(settings);
      setEgressAllowlistDraft(settings.egress_allowlist.join("\n"));
    } else if (onlyThemeChanged) {
      setDraft((d) => ({ ...d, ui_theme: settings.ui_theme }));
    } else {
      // Preserve unsaved edits; sync server-applied roots if they changed.
      setDraft((d) =>
        settings.external_model_roots.join("\n") !== prev.external_model_roots.join("\n")
          ? { ...d, external_model_roots: settings.external_model_roots, ui_theme: settings.ui_theme }
          : { ...d, ui_theme: d.ui_theme === prev.ui_theme ? settings.ui_theme : d.ui_theme },
      );
    }
    prevSettingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    api
      .getHfTokenStatus()
      .then((res) => setHfConfigured(res.configured))
      .catch(() => {});
  }, []);

  const gpus = hardware?.gpus ?? [];

  const parseEgressAllowlist = (text: string): string[] =>
    text
      .split("\n")
      .map((x) => x.trim())
      .filter(Boolean);

  const handleSave = async () => {
    setSaving(true);
    try {
      const nextDraft: SettingsConfig = {
        ...draft,
        egress_allowlist: parseEgressAllowlist(egressAllowlistDraft),
      };
      setDraft(nextDraft);
      await onSaveSettings(nextDraft);
      onToast("Settings saved");
    } catch (err) {
      onToast(`Save failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const updatePowerLimit = (profileIdx: number, pci: string, rawValue: string) => {
    setDraft((prev) => {
      const next = prev.power_profiles.map((p, i) => {
        if (i !== profileIdx) return p;
        const nextLimits = { ...p.limits_w };
        const trimmed = rawValue.trim();
        const parsed = Number(trimmed);
        if (!trimmed || !Number.isFinite(parsed) || parsed <= 0) {
          delete nextLimits[pci];
        } else {
          nextLimits[pci] = Math.round(parsed);
        }
        return { ...p, limits_w: nextLimits };
      });
      return { ...prev, power_profiles: next };
    });
  };

  const addPowerProfile = () => {
    const n = draft.power_profiles.length + 1;
    setDraft((prev) => ({
      ...prev,
      power_profiles: [
        ...prev.power_profiles,
        { id: `profile-${n}`, label: `Profile ${n}`, limits_w: {} },
      ],
    }));
  };

  const handleSaveHfToken = async () => {
    if (!hfToken.trim()) return;
    try {
      await api.setHfToken(hfToken.trim());
      setHfToken("");
      setHfConfigured(true);
      onToast("Saved HF_TOKEN into chmod 0600 secrets.env");
    } catch (err) {
      onToast(`Failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleAddExternalRoot = async () => {
    const trimmed = newRootPath.trim();
    if (!trimmed) return;
    setRootBusy(true);
    try {
      const res = await api.addExternalRoot(trimmed);
      setDraft((prev) => ({ ...prev, external_model_roots: res.external_model_roots }));
      setNewRootPath("");
      onToast(`Added model root: ${trimmed}`);
    } catch (err) {
      onToast(`Add root failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRootBusy(false);
    }
  };

  const handleRemoveExternalRoot = async (path: string) => {
    setRootBusy(true);
    try {
      const res = await api.removeExternalRoot(path);
      setDraft((prev) => ({ ...prev, external_model_roots: res.external_model_roots }));
      onToast(`Removed model root: ${path}`);
    } catch (err) {
      onToast(`Remove root failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRootBusy(false);
    }
  };

  return (
    <div className="space-y-6 pb-10">
      {/* Sticky Top Header with Save */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Settings</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Scrollable configuration for Roles, Appearance, Power Profiles, Networking, and
            Sandboxing.
          </p>
        </div>
        <button
          type="button"
          disabled={saving}
          onClick={handleSave}
          className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-xs font-semibold ch-btn-primary"
        >
          <Save className="w-3.5 h-3.5" />
          {saving ? "Saving..." : "Save Settings"}
        </button>
      </div>

      {/* Dynamic Hardware Drift Alert (if present) */}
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
                  Affected configs:{" "}
                  <code>{affectedConfigIds.join(", ") || "none"}</code>.
                  Using conservative fallback capacities until recalibrated.
                </div>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {affectedConfigIds.map((sid) => (
                <button
                  key={sid}
                  type="button"
                  onClick={async () => {
                    try {
                      const res = await api.recalibrateConfig(sid);
                      onToast(`Queued recalibration for ${sid} (${res.run_id})`);
                    } catch (err) {
                      onToast(
                        `Recalibration failed: ${err instanceof Error ? err.message : String(err)}`,
                      );
                    }
                  }}
                  className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
                >
                  Recalibrate {sid}
                </button>
              ))}
              <button
                type="button"
                onClick={onRescanHardware}
                className="px-3 py-1.5 rounded-lg ch-btn font-medium"
              >
                Rescan Hardware
              </button>
            </div>
          </div>
        );
      })()}

      {/* 1. Appearance & Thermal Thresholds */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div>
          <h2 className="font-semibold text-sm">Appearance &amp; Thermal Thresholds</h2>
          <p className="text-[var(--ch-muted)] mt-0.5">
            Theme palette and temperature color breakpoints used in Rig and Header telemetry.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <div className="space-y-2">
            <div className="font-medium text-[var(--ch-muted)]">UI Theme</div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {(
                [
                  ["dark", "Dark"],
                  ["light", "Light"],
                  ["catppuccin", "Catppuccin"],
                  ["tokyo-night", "Tokyo Night"],
                  ["nord", "Nord"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    setDraft((prev) => ({ ...prev, ui_theme: id }));
                    onThemeChange(id);
                  }}
                  className={`px-3 py-2 rounded-lg text-left border ${
                    draft.ui_theme === id ? "ch-card font-semibold" : "ch-surface"
                  }`}
                  style={{
                    borderColor: draft.ui_theme === id ? "var(--ch-accent)" : undefined,
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3 tnum">
            <div className="space-y-1">
              <div className="flex justify-between">
                <span className="text-[var(--ch-muted)]">Warm Warning (Orange)</span>
                <span className="font-mono font-semibold" style={{ color: "var(--ch-warn)" }}>
                  {draft.temp_warn_c}°C
                </span>
              </div>
              <input
                type="range"
                min={50}
                max={80}
                value={draft.temp_warn_c}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, temp_warn_c: Number(e.target.value) }))
                }
                className="w-full"
                style={{ accentColor: "var(--ch-warn)" }}
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between">
                <span className="text-[var(--ch-muted)]">Critical Threshold (Red)</span>
                <span className="font-mono font-semibold" style={{ color: "var(--ch-err)" }}>
                  {draft.temp_crit_c}°C
                </span>
              </div>
              <input
                type="range"
                min={65}
                max={95}
                value={draft.temp_crit_c}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, temp_crit_c: Number(e.target.value) }))
                }
                className="w-full"
                style={{ accentColor: "var(--ch-err)" }}
              />
            </div>
          </div>
        </div>
      </section>

      {/* 3. Power Control & Profiles (Configure here, switch live on Rig) */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-sm">Power Control &amp; Profiles</h2>
            <p className="text-[var(--ch-muted)] mt-0.5">
              Zero-sudo telemetry is always on. Enable opt-in power limiting (clamped{" "}
              <code>chassis-priv-helper</code>) to configure named profiles and switch them live on
              the Rig page.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 cursor-pointer font-medium">
            <input
              type="checkbox"
              checked={draft.power_enabled}
              onChange={(e) => setDraft((prev) => ({ ...prev, power_enabled: e.target.checked }))}
              style={{ accentColor: "var(--ch-accent)" }}
            />
            Enable Power Control
          </label>
        </div>

        {draft.power_enabled && (
          <div className="space-y-3 pt-2 border-t ch-divider">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <label className="space-y-1">
                <span className="text-[var(--ch-muted)]">Combined Rig PSU Cap (Watts)</span>
                <input
                  type="number"
                  min={100}
                  max={4000}
                  placeholder="Optional"
                  value={draft.power_psu_cap_w ?? ""}
                  onChange={(e) =>
                    setDraft((prev) => ({
                      ...prev,
                      power_psu_cap_w: e.target.value === "" ? null : Number(e.target.value),
                    }))
                  }
                  className="block w-44 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              </label>
              <button
                type="button"
                onClick={addPowerProfile}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn"
              >
                <Plus className="w-3.5 h-3.5" />
                Add Power Profile
              </button>
            </div>

            <div className="space-y-2.5">
              {draft.power_profiles.map((prof, pIdx) => (
                <div key={prof.id} className="p-3 rounded-lg ch-surface space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <input
                      type="text"
                      value={prof.label}
                      onChange={(e) => {
                        const next = [...draft.power_profiles];
                        next[pIdx] = { ...next[pIdx], label: e.target.value };
                        setDraft((prev) => ({ ...prev, power_profiles: next }));
                      }}
                      className="px-2.5 py-1 rounded-lg ch-btn font-semibold"
                    />
                    <span className="font-mono text-[var(--ch-muted)]">{prof.id}</span>
                  </div>
                  {gpus.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                      {gpus.map((g) => (
                        <label
                          key={g.gpu_uuid}
                          className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded ch-card"
                        >
                          <span className="truncate">
                            {g.pool.toUpperCase()} ({g.name})
                          </span>
                          <input
                            type="number"
                            min={Math.round(g.power_min_w ?? 100)}
                            max={Math.round(g.power_max_w ?? 600)}
                            placeholder={`${Math.round(g.power_default_w ?? 300)}W`}
                            value={prof.limits_w[g.pci_bus_id] ?? ""}
                            onChange={(e) =>
                              updatePowerLimit(pIdx, g.pci_bus_id, e.target.value)
                            }
                            className="w-20 px-2 py-1 rounded ch-btn font-mono text-right"
                          />
                        </label>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* 4. Credentials & Hugging Face Token */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-sm">Credentials</h2>
            <p className="text-[var(--ch-muted)] mt-0.5">
              Secrets live strictly in <code>chmod 0600</code> files and never cross into worker
              sandboxes. LAN, Tailscale, and API keys live in the dedicated Network tab.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenNetwork}
            className="px-3 py-1.5 rounded-lg ch-btn font-medium"
          >
            Open Network &amp; Access →
          </button>
        </div>

        <div className="p-3.5 rounded-lg ch-surface space-y-2.5 max-w-xl">
          <div className="flex items-center justify-between">
            <span className="font-semibold">Hugging Face Token (HF_TOKEN)</span>
            <span className={`px-2 py-0.5 rounded-full ${hfConfigured ? "ch-pill-ok" : "ch-surface"}`}>
              {hfConfigured ? "Configured (0600)" : "Not set"}
            </span>
          </div>
          <p className="text-[var(--ch-muted)]">
            Unlocks gated repos and authenticated downloads via EgressWatchdog.
          </p>
          <div className="flex gap-2">
            <input
              type="password"
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
              placeholder="hf_..."
              className="flex-1 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
            <button
              type="button"
              onClick={handleSaveHfToken}
              className="px-3 py-1.5 rounded-lg ch-btn"
            >
              Save Token
            </button>
          </div>
        </div>
      </section>

      {/* 5. GPU Headroom & External Model Roots */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div>
          <h2 className="font-semibold text-sm">GPU Headroom &amp; External Model Roots</h2>
          <p className="text-[var(--ch-muted)] mt-0.5">
            VRAM headroom reservations for placement planning and additional directories scanned for
            model artifacts.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <label className="space-y-1 p-3 rounded-lg ch-surface">
            <span className="text-[var(--ch-muted)]">Display GPU Headroom (MiB)</span>
            <input
              type="number"
              min={0}
              max={16384}
              step={64}
              value={draft.display_gpu_headroom_mib}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  display_gpu_headroom_mib: Math.max(0, Number(e.target.value) || 0),
                }))
              }
              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>
          <label className="space-y-1 p-3 rounded-lg ch-surface">
            <span className="text-[var(--ch-muted)]">Headless GPU Headroom (MiB)</span>
            <input
              type="number"
              min={0}
              max={16384}
              step={64}
              value={draft.headless_gpu_headroom_mib}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  headless_gpu_headroom_mib: Math.max(0, Number(e.target.value) || 0),
                }))
              }
              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>
        </div>

        <div className="space-y-2.5 pt-2 border-t ch-divider">
          <div className="font-medium text-[var(--ch-muted)]">External Model Roots</div>
          <div className="flex gap-2">
            <input
              type="text"
              value={newRootPath}
              onChange={(e) => setNewRootPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddExternalRoot();
                }
              }}
              placeholder="/mnt/models/gguf"
              className="flex-1 px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
            <button
              type="button"
              disabled={rootBusy || !newRootPath.trim()}
              onClick={handleAddExternalRoot}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn"
            >
              <Plus className="w-3.5 h-3.5" />
              Add Root
            </button>
          </div>
          {draft.external_model_roots.length === 0 ? (
            <div className="p-3 rounded-lg ch-surface text-[var(--ch-muted)]">
              No external model roots configured.
            </div>
          ) : (
            <div className="space-y-1.5">
              {draft.external_model_roots.map((rootPath) => (
                <div
                  key={rootPath}
                  className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg ch-surface"
                >
                  <span className="font-mono truncate">{rootPath}</span>
                  <button
                    type="button"
                    disabled={rootBusy}
                    onClick={() => handleRemoveExternalRoot(rootPath)}
                    className="p-1.5 rounded ch-btn-ghost text-[var(--ch-err)] shrink-0"
                    title={`Remove ${rootPath}`}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* 6. Sandbox & EgressWatchdog */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div>
          <h2 className="font-semibold text-sm">Sandbox &amp; EgressWatchdog</h2>
          <p className="text-[var(--ch-muted)] mt-0.5">
            Linux <code>bwrap --unshare-net</code> gives workers zero kernel network egress;
            downloads route through the logging EgressWatchdog proxy.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-3">
            <label className="flex items-start gap-2.5 p-3 rounded-lg ch-surface cursor-pointer">
              <input
                type="checkbox"
                checked={draft.sandbox_default === "linux_bwrap_offline"}
                onChange={(e) =>
                  setDraft((prev) => ({
                    ...prev,
                    sandbox_default: e.target.checked ? "linux_bwrap_offline" : "direct",
                  }))
                }
                style={{ accentColor: "var(--ch-accent)" }}
                className="mt-0.5"
              />
              <div>
                <div className="font-semibold">Linux bwrap --unshare-net by default</div>
                <div className="text-[var(--ch-muted)]">
                  Masks $HOME, config/, data/db/, drops all capabilities, bridges loopback via UDS.
                </div>
              </div>
            </label>

            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">EgressWatchdog Allowed Domains</span>
              <textarea
                rows={4}
                value={egressAllowlistDraft}
                onChange={(e) => setEgressAllowlistDraft(e.target.value)}
                onBlur={() =>
                  setDraft((prev) => ({
                    ...prev,
                    egress_allowlist: parseEgressAllowlist(egressAllowlistDraft),
                  }))
                }
                className="w-full p-2.5 rounded-lg ch-btn font-mono"
              />
            </label>
          </div>

          <div className="space-y-2">
            <div className="font-medium text-[var(--ch-muted)]">Recent EgressWatchdog Events</div>
            <div className="max-h-48 overflow-y-auto space-y-1.5 font-mono">
              {egressEvents.length === 0 ? (
                <div className="p-3 rounded-lg ch-surface font-sans text-[var(--ch-muted)]">
                  No mediated egress events recorded yet.
                </div>
              ) : (
                egressEvents.slice(0, 15).map((ev) => (
                  <div
                    key={ev.id}
                    className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded ch-surface"
                  >
                    <span className="truncate">{ev.target ?? ev.action}</span>
                    <span
                      style={{
                        color: ev.action.includes("block") ? "var(--ch-err)" : "var(--ch-success)",
                      }}
                    >
                      {ev.action}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
