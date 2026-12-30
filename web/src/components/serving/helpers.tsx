import type { RolesConfig, RunConfig } from "../../types/chassis";
import { resolveRoleColor } from "../../utils/format";

export const QUICK_SWITCH_MIN_SLOTS = 4;
export const EMPTY_SLOT_BORDER =
  "color-mix(in srgb, var(--ch-muted) 50%, var(--ch-border))";
export const QUICK_SWITCH_EXTRAS_STORAGE = "chassis.quickSwitchExtras";
export const QUICK_SWITCH_ORDER_STORAGE = "chassis.quickSwitchOrder";

export function readStringListStorage(key: string): string[] {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed)
      ? parsed.filter((x): x is string => typeof x === "string")
      : [];
  } catch {
    return [];
  }
}

export function configAccentColor(
  config: RunConfig,
  roles: RolesConfig | null,
): string | null {
  const raw = roles?.roles.find((r) => r.config_id === config.config_id)?.color;
  return raw ? resolveRoleColor(raw) : null;
}

export function pinnedRolesFor(config: RunConfig, roles: RolesConfig | null) {
  return (roles?.roles ?? []).filter((r) => r.config_id === config.config_id);
}

export function RoleBadges({
  config,
  roles,
}: {
  config: RunConfig;
  roles: RolesConfig | null;
}) {
  const rs = pinnedRolesFor(config, roles);
  if (!rs.length) return null;
  return (
    <div className="flex gap-1 flex-wrap mt-1">
      {rs.map((r) => {
        const col = resolveRoleColor(r.color);
        return (
          <span
            key={r.id}
            className="inline-flex items-center px-1.5 py-0.5 rounded-[4px] text-[10px] font-medium border leading-none"
            style={{
              backgroundColor: `color-mix(in srgb, ${col} 16%, transparent)`,
              borderColor: `color-mix(in srgb, ${col} 38%, transparent)`,
              color: col,
            }}
          >
            {r.label}
          </span>
        );
      })}
    </div>
  );
}

export function isModelLoadingState(st: string | undefined): boolean {
  return st === "starting" || st === "loading";
}

export function isModelStoppingState(st: string | undefined): boolean {
  return st === "stopping" || st === "unloading";
}

export function isModelReadyState(st: string | undefined): boolean {
  return st === "ready" || st === "running";
}
