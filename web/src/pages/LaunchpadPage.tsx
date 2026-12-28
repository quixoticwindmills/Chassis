import { useState } from "react";
import { Plus, Star } from "lucide-react";
import type {
  EngineSummary,
  HardwareProfile,
  MatrixRow,
  ModelArtifact,
  RolesConfig,
  RouterStatus,
  SettingsConfig,
  SlotConfig,
} from "../types/chassis";
import { estimateClientMemory, findRole } from "../utils/format";
import { SlotCard } from "../components/SlotCard";

interface LaunchpadPageProps {
  slots: SlotConfig[];
  artifacts: ModelArtifact[];
  engines: EngineSummary[];
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  routerStatus: RouterStatus | null;
  matrixRows: MatrixRow[];
  onActivateMode: (modeId: string) => void;
  onInspectSlot: (slotId: string, tab: "overview" | "modify") => void;
  onToggleStar: (slot: SlotConfig) => void;
  onDuplicateSlot: (slot: SlotConfig) => void;
  onToggleLaunch: (slot: SlotConfig, currentlyLoaded: boolean) => void;
  onGoToModels: () => void;
}

export function LaunchpadPage({
  slots,
  artifacts,
  engines,
  hardware,
  settings,
  roles,
  routerStatus,
  matrixRows,
  onActivateMode,
  onInspectSlot,
  onToggleStar,
  onDuplicateSlot,
  onToggleLaunch,
  onGoToModels,
}: LaunchpadPageProps) {
  const [roleFilter, setRoleFilter] = useState<string>("all");

  const activeMode = roles?.active_mode ?? "daily_driver";
  const activeModePins = roles?.modes[activeMode]?.roles ?? {};
  const modelStates = routerStatus?.live.model_states ?? {};
  const gpus = hardware?.gpus ?? [];
  const targetRam = hardware?.host_memory.ram_usable_mib ?? 65536;

  const getSlotHelpers = (slot: SlotConfig) => {
    const artifact = artifacts.find((a) => a.artifact_id === slot.artifact_id);
    const role = findRole(settings.role_definitions, slot.role_id);
    const poolVram =
      slot.placement.gpus.reduce((acc, b) => {
        const g = gpus.find((x) => x.pool === b.pool || x.gpu_uuid === b.gpu_uuid);
        return acc + (g?.vram_usable_mib ?? 24576);
      }, 0) ||
      gpus[0]?.vram_usable_mib ||
      24576;
    const eng = engines.find((e) => e.id === slot.engine_component);
    const memorySim = estimateClientMemory(artifact, slot, poolVram, targetRam, eng);
    const st = modelStates[slot.slot_id];
    const isLoaded = st === "ready" || st === "running" || st === "starting";
    const isPinnedRole = Boolean(role.api_exposed && activeModePins[role.id] === slot.slot_id);
    const matchingRows = matrixRows.filter(
      (r) =>
        r.source !== "community" &&
        r.engine === slot.engine_component &&
        (artifact?.sha256 ? r.artifact_sha256 === artifact.sha256 : true),
    );
    const measuredDecodeTps = matchingRows.length
      ? Math.max(...matchingRows.map((r) => Number(r.decode_tps ?? 0)))
      : null;

    return { artifact, role, memorySim, isLoaded, isPinnedRole, measuredDecodeTps };
  };

  const renderCard = (slot: SlotConfig) => {
    const h = getSlotHelpers(slot);
    return (
      <SlotCard
        key={slot.slot_id}
        slot={slot}
        role={h.role}
        artifact={h.artifact}
        memorySim={h.memorySim}
        isLoaded={h.isLoaded}
        isPinnedRole={h.isPinnedRole}
        measuredDecodeTps={h.measuredDecodeTps}
        onInspect={onInspectSlot}
        onToggleStar={onToggleStar}
        onDuplicate={onDuplicateSlot}
        onToggleLaunch={onToggleLaunch}
      />
    );
  };

  const starred = slots.filter((s) => s.starred);
  const visibleRoles =
    roleFilter === "all"
      ? settings.role_definitions
      : settings.role_definitions.filter((r) => r.id === roleFilter);
  const unassigned =
    roleFilter === "all"
      ? slots.filter((s) => !settings.role_definitions.some((r) => r.id === s.role_id))
      : [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Launchpad</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Starred launches &amp; role-grouped launch configs. Click any card for specs, full
            sampler controls, and live memory simulation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {roles && Object.keys(roles.modes).length > 0 && (
            <div
              className="flex items-center p-0.5 rounded-lg border ch-divider text-xs"
              style={{ backgroundColor: "var(--ch-surface)" }}
            >
              {Object.entries(roles.modes).map(([id, mode]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onActivateMode(id)}
                  className={`px-2.5 py-1 rounded-md transition ${
                    activeMode === id ? "ch-card font-semibold" : "text-[var(--ch-muted)]"
                  }`}
                >
                  {mode.label}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={onGoToModels}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn-primary"
          >
            <Plus className="w-3.5 h-3.5" />
            New Config
          </button>
        </div>
      </div>

      {/* Role Filter Pills */}
      <div className="flex flex-wrap items-center gap-1 pb-1">
        <button
          type="button"
          onClick={() => setRoleFilter("all")}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border transition ${
            roleFilter === "all" ? "ch-card" : "border-transparent text-[var(--ch-muted)]"
          }`}
        >
          All Roles
        </button>
        {settings.role_definitions.map((r) => (
          <button
            key={r.id}
            type="button"
            onClick={() => setRoleFilter(r.id)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border transition ${
              roleFilter === r.id ? "ch-card" : "border-transparent text-[var(--ch-muted)]"
            }`}
          >
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: r.color }} />
            {r.label}
          </button>
        ))}
      </div>

      {slots.length === 0 ? (
        <div className="ch-card rounded-xl p-10 text-center space-y-3">
          <div className="text-sm font-semibold">No Launch Configs Yet</div>
          <p className="text-xs text-[var(--ch-muted)] max-w-md mx-auto">
            Add or scan local model artifacts in the Models tab, then create your first Launch
            Config to start serving via <code>llama-swap</code>.
          </p>
          <button
            type="button"
            onClick={onGoToModels}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium ch-btn-primary"
          >
            <Plus className="w-3.5 h-3.5" />
            Open Models
          </button>
        </div>
      ) : (
        <>
          {/* Starred Section */}
          {roleFilter === "all" && starred.length > 0 && (
            <section className="space-y-3">
              <div className="flex items-center gap-2">
                <Star className="w-4 h-4 fill-current" style={{ color: "var(--ch-warn)" }} />
                <h2 className="text-sm font-semibold tracking-tight">Starred Launches</h2>
                <span className="text-xs tnum text-[var(--ch-muted)]">{starred.length}</span>
              </div>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
                {starred.map(renderCard)}
              </div>
            </section>
          )}

          {/* Role Sections */}
          {visibleRoles.map((role) => {
            const items = slots.filter((s) => s.role_id === role.id);
            if (!items.length) return null;
            return (
              <section key={role.id} className="space-y-3">
                <div className="flex items-center gap-2.5 pt-1 flex-wrap">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: role.color }} />
                  <h2 className="text-sm font-semibold tracking-tight">{role.label}</h2>
                  {role.desc && (
                    <span className="text-xs text-[var(--ch-muted)] hidden sm:inline">
                      — {role.desc}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
                  {items.map(renderCard)}
                </div>
              </section>
            );
          })}

          {/* Unassigned Fallback */}
          {unassigned.length > 0 && (
            <section className="space-y-3">
              <div className="flex items-center gap-2 pt-1">
                <span className="w-2.5 h-2.5 rounded-full bg-[var(--ch-muted)]" />
                <h2 className="text-sm font-semibold tracking-tight">Unassigned</h2>
              </div>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
                {unassigned.map(renderCard)}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
