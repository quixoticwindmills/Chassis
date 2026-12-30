export type SortKey = "default" | "speed" | "context" | "reasoning" | "size" | "name";
export type SortDir = "desc" | "asc";
export type GpuFilter = "all" | "single" | "multi";
export type StatusFilter = "all" | "running" | "benchmarked" | "unbenched";

export type DragPayload =
  | { kind: "role"; roleId: string }
  | { kind: "config"; configId: string }
  | { kind: "bench"; roleId: string; configId: string };

export const EMPTY_BENCH_SLOTS = 5;
export const EMPTY_SLOT_BORDER = "color-mix(in srgb, var(--ch-muted) 50%, var(--ch-border))";

export interface BenchViewFilter {
  sortKey: SortKey;
  sortDir: SortDir;
  family: string;
  engine: string;
  gpu: GpuFilter;
  status: StatusFilter;
  search: string;
}

export const DEFAULT_BENCH_FILTER: BenchViewFilter = {
  sortKey: "default",
  sortDir: "desc",
  family: "all",
  engine: "all",
  gpu: "all",
  status: "all",
  search: "",
};
export const SORT_KEY_STORAGE = "chassis.savedConfigsSort";
export const SORT_DIR_STORAGE = "chassis.savedConfigsSortDir";
export const BENCH_ORDER_STORAGE = "chassis.swapBenchOrder";

export const REASONING_RANK: Record<string, number> = {
  high: 4,
  medium: 3,
  low: 2,
  off: 1,
  none: 0,
};

export function readSavedSortKey(): SortKey {
  try {
    const raw = window.localStorage.getItem(SORT_KEY_STORAGE);
    if (
      raw === "default" ||
      raw === "speed" ||
      raw === "context" ||
      raw === "reasoning" ||
      raw === "size" ||
      raw === "name"
    ) {
      return raw;
    }
  } catch {
    // ignore storage errors
  }
  return "default";
}

export function readSavedSortDir(): SortDir {
  try {
    const raw = window.localStorage.getItem(SORT_DIR_STORAGE);
    if (raw === "asc" || raw === "desc") return raw;
  } catch {
    // ignore storage errors
  }
  return "desc";
}

export function readSavedBenchOrder(): Record<string, string[]> {
  try {
    const raw = window.localStorage.getItem(BENCH_ORDER_STORAGE);
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return parsed as Record<string, string[]>;
      }
    }
  } catch {
    // ignore storage errors
  }
  return {};
}
