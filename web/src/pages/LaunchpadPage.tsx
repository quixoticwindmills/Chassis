import { useMemo, useRef, useState } from "react";
import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  Check,
  Filter,
  GripVertical,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Star,
  Trash2,
  Unlink,
  X,
} from "lucide-react";
import type {
  ApiRole,
  EngineSummary,
  HardwareProfile,
  MatrixRow,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RouterStatus,
  RunConfig,
  SettingsConfig,
} from "../types/chassis";
import {
  findRoleByTag,
  fmtCtx,
  resolveRoleColor,
  ROLE_COLOR_TOKENS,
  ROLE_PALETTE,
  roleColorToHex,
} from "../utils/format";
import { ConfigCard } from "../components/ConfigCard";

interface LaunchpadPageProps {
  configs: RunConfig[];
  artifacts: ModelArtifact[];
  families: ModelFamily[];
  engines: EngineSummary[];
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  routerStatus: RouterStatus | null;
  matrixRows: MatrixRow[];
  onInspectConfig: (configId: string) => void;
  onToggleStar: (config: RunConfig) => void;
  onRenameConfig?: (config: RunConfig, nextDisplayName: string | null) => Promise<void>;
  onDuplicateConfig: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onToggleLaunchRole?: (role: ApiRole, bound: RunConfig, currentlyLoaded: boolean) => void;
  onGoToModels: () => void;
  onPinToRole?: (roleId: string, configId: string) => Promise<void>;
  onUnpinRole?: (roleId: string) => Promise<void>;
  onToggleConfigTag?: (config: RunConfig, tag: string, add: boolean) => Promise<void>;
  onCreateRole?: (role: ApiRole) => Promise<void>;
  onUpdateRole?: (role: ApiRole) => Promise<void>;
  onDeleteRole?: (roleId: string) => Promise<void>;
  onReorderRoles?: (nextRoles: ApiRole[]) => Promise<void>;
  onToast?: (msg: string) => void;
}

type SortKey = "default" | "speed" | "context" | "reasoning" | "size" | "name";
type SortDir = "desc" | "asc";
type GpuFilter = "all" | "single" | "multi";
type StatusFilter = "all" | "running" | "benchmarked" | "unbenched";

type DragPayload =
  | { kind: "role"; roleId: string }
  | { kind: "config"; configId: string }
  | { kind: "bench"; roleId: string; configId: string };

const EMPTY_BENCH_SLOTS = 5;
const EMPTY_SLOT_BORDER = "color-mix(in srgb, var(--ch-muted) 50%, var(--ch-border))";

interface BenchViewFilter {
  sortKey: SortKey;
  sortDir: SortDir;
  family: string;
  engine: string;
  gpu: GpuFilter;
  status: StatusFilter;
  search: string;
}

const DEFAULT_BENCH_FILTER: BenchViewFilter = {
  sortKey: "default",
  sortDir: "desc",
  family: "all",
  engine: "all",
  gpu: "all",
  status: "all",
  search: "",
};
const SORT_KEY_STORAGE = "chassis.savedConfigsSort";
const SORT_DIR_STORAGE = "chassis.savedConfigsSortDir";
const BENCH_ORDER_STORAGE = "chassis.swapBenchOrder";

const REASONING_RANK: Record<string, number> = {
  high: 4,
  medium: 3,
  low: 2,
  off: 1,
  none: 0,
};

function readSavedSortKey(): SortKey {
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

function readSavedSortDir(): SortDir {
  try {
    const raw = window.localStorage.getItem(SORT_DIR_STORAGE);
    if (raw === "asc" || raw === "desc") return raw;
  } catch {
    // ignore storage errors
  }
  return "desc";
}

function readSavedBenchOrder(): Record<string, string[]> {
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

export function LaunchpadPage(props: LaunchpadPageProps) {
  const { configs, artifacts, families, roles, routerStatus, matrixRows } = props;

  // Saved Configs filter & sort state
  const [tagFilter, setTagFilter] = useState<string>("all");
  const [familyFilter, setFamilyFilter] = useState<string>("all");
  const [engineFilter, setEngineFilter] = useState<string>("all");
  const [gpuFilter, setGpuFilter] = useState<GpuFilter>("all");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>(readSavedSortKey);
  const [sortDir, setSortDir] = useState<SortDir>(readSavedSortDir);

  // Per-role swap bench filter/sort & persisted custom order
  const [benchFilters, setBenchFilters] = useState<Record<string, BenchViewFilter>>({});
  const [openBenchFilterRoleId, setOpenBenchFilterRoleId] = useState<string | null>(null);
  const [benchOrder, setBenchOrder] = useState<Record<string, string[]>>(readSavedBenchOrder);

  const getBenchFilter = (roleId: string): BenchViewFilter =>
    benchFilters[roleId] ?? DEFAULT_BENCH_FILTER;

  const patchBenchFilter = (roleId: string, patch: Partial<BenchViewFilter>) => {
    setBenchFilters((prev) => ({
      ...prev,
      [roleId]: { ...(prev[roleId] ?? DEFAULT_BENCH_FILTER), ...patch },
    }));
  };

  // Modals & action state
  const [busy, setBusy] = useState<string | null>(null);
  const [roleForm, setRoleForm] = useState<{ isNew: boolean; role: ApiRole } | null>(null);
  const [roleFormError, setRoleFormError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [picker, setPicker] = useState<{ role: ApiRole; mode: "pin" | "bench" } | null>(null);
  const [pickerSearch, setPickerSearch] = useState("");

  // Unified drag-and-drop state (role reorder | config->role/bench | bench row reorder)
  const [drag, setDrag] = useState<DragPayload | null>(null);
  const [roleDropOver, setRoleDropOver] = useState<{ id: string; pos: "before" | "after" } | null>(
    null,
  );
  const [slotDropRoleId, setSlotDropRoleId] = useState<string | null>(null);
  const [benchDropRoleId, setBenchDropRoleId] = useState<string | null>(null);
  const [benchRowDrop, setBenchRowDrop] = useState<{
    roleId: string;
    configId: string;
    pos: "before" | "after";
  } | null>(null);

  const savedConfigsRef = useRef<HTMLElement | null>(null);
  const roleArticleRefs = useRef<Record<string, HTMLElement | null>>({});

  const apiRoles = roles?.roles ?? [];
  const modelStates = routerStatus?.live.model_states ?? {};

  const updateSortKey = (next: SortKey) => {
    setSortKey(next);
    const defaultDir: SortDir = next === "name" ? "asc" : "desc";
    setSortDir(defaultDir);
    try {
      window.localStorage.setItem(SORT_KEY_STORAGE, next);
      window.localStorage.setItem(SORT_DIR_STORAGE, defaultDir);
    } catch {
      // ignore storage errors
    }
  };

  const toggleSortDir = () => {
    setSortDir((prev) => {
      const next: SortDir = prev === "desc" ? "asc" : "desc";
      try {
        window.localStorage.setItem(SORT_DIR_STORAGE, next);
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const saveBenchOrderForRole = (roleId: string, orderedIds: string[]) => {
    setBenchOrder((prev) => {
      const next = { ...prev, [roleId]: orderedIds };
      try {
        window.localStorage.setItem(BENCH_ORDER_STORAGE, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const clearAllDrag = () => {
    setDrag(null);
    setRoleDropOver(null);
    setSlotDropRoleId(null);
    setBenchDropRoleId(null);
    setBenchRowDrop(null);
  };

  const familyByArtifact = useMemo(() => {
    const map = new Map<string, ModelFamily>();
    for (const fam of families) {
      for (const v of fam.variants) {
        map.set(v.artifact_id, fam);
      }
    }
    return map;
  }, [families]);

  const { roleTags, customTags } = useMemo(() => {
    const rTags = apiRoles.map((r) => r.id);
    const rTagSet = new Set(rTags.map((t) => t.toLowerCase()));
    const cTags = [...new Set(configs.flatMap((c) => c.tags ?? []))]
      .filter((t) => !rTagSet.has(t.toLowerCase()))
      .sort();
    return { roleTags: rTags, customTags: cTags };
  }, [apiRoles, configs]);

  const availableFamilies = useMemo(() => {
    const seen = new Map<string, string>();
    for (const c of configs) {
      const fam = familyByArtifact.get(c.artifact_id);
      if (fam) seen.set(fam.family_id, fam.name);
    }
    return [...seen.entries()].sort((a, b) => a[1].localeCompare(b[1]));
  }, [configs, familyByArtifact]);

  const availableEngines = useMemo(() => {
    return [...new Set(configs.map((c) => c.engine_component))].sort();
  }, [configs]);

  const rolesFor = (cid: string) => apiRoles.filter((r) => r.config_id === cid);

  const helpers = (config: RunConfig) => {
    const artifact = artifacts.find((a) => a.artifact_id === config.artifact_id);
    const family = familyByArtifact.get(config.artifact_id);
    const st = modelStates[config.config_id];
    const isLoaded = st === "ready" || st === "running";
    const isLoading = st === "starting" || st === "loading";
    const rows = matrixRows.filter(
      (r) =>
        r.source !== "community" &&
        r.engine === config.engine_component &&
        (artifact?.sha256 ? r.artifact_sha256 === artifact.sha256 : true),
    );
    return {
      artifact,
      family,
      isLoaded,
      isLoading,
      measuredDecodeTps: rows.length ? Math.max(...rows.map((r) => Number(r.decode_tps ?? 0))) : null,
    };
  };

  const handleCardTagClick = (tag: string, fromRoleBay: boolean) => {
    const isSame = tagFilter.toLowerCase() === tag.toLowerCase();
    if (isSame && !fromRoleBay) {
      setTagFilter("all");
      return;
    }
    setTagFilter(tag);
    if (fromRoleBay) {
      window.requestAnimationFrame(() => {
        savedConfigsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  };

  const handleDropRole = (targetRoleId: string, pos: "before" | "after") => {
    if (!drag || drag.kind !== "role" || drag.roleId === targetRoleId || !props.onReorderRoles) {
      return;
    }
    const fromIdx = apiRoles.findIndex((r) => r.id === drag.roleId);
    if (fromIdx < 0) return;
    const next = [...apiRoles];
    const [moved] = next.splice(fromIdx, 1);
    const targetIdx = next.findIndex((r) => r.id === targetRoleId);
    if (targetIdx < 0) return;
    const insertIdx = pos === "before" ? targetIdx : targetIdx + 1;
    next.splice(insertIdx, 0, moved);
    const unchanged = next.every((r, i) => r.id === apiRoles[i]?.id);
    if (!unchanged) {
      void props.onReorderRoles(next);
    }
  };

  const handleDropBenchReorder = (
    roleId: string,
    currentList: RunConfig[],
    targetConfigId: string,
    pos: "before" | "after",
  ) => {
    if (!drag || drag.kind !== "bench" || drag.roleId !== roleId) return;
    if (drag.configId === targetConfigId) return;
    const ids = currentList.map((c) => c.config_id);
    const fromIdx = ids.indexOf(drag.configId);
    if (fromIdx < 0) return;
    const next = [...ids];
    const [moved] = next.splice(fromIdx, 1);
    const targetIdx = next.indexOf(targetConfigId);
    if (targetIdx < 0) return;
    next.splice(pos === "before" ? targetIdx : targetIdx + 1, 0, moved);
    saveBenchOrderForRole(roleId, next);
  };

  const renderCard = (config: RunConfig, roleOverride?: ApiRole) => {
    const h = helpers(config);
    const canDragCard = !roleOverride && config.enabled;
    return (
      <ConfigCard
        key={config.config_id}
        config={config}
        pinnedRoles={rolesFor(config.config_id)}
        allRoles={apiRoles}
        artifact={h.artifact}
        family={h.family}
        isLoaded={h.isLoaded}
        isLoading={h.isLoading}
        measuredDecodeTps={h.measuredDecodeTps}
        onInspect={props.onInspectConfig}
        onToggleStar={props.onToggleStar}
        onRename={props.onRenameConfig}
        onDuplicate={props.onDuplicateConfig}
        onSelectTag={(tag) => handleCardTagClick(tag, Boolean(roleOverride))}
        draggableCard={canDragCard}
        onDragStartCard={(e, cfg) => {
          setDrag({ kind: "config", configId: cfg.config_id });
          e.dataTransfer.effectAllowed = "copyMove";
          e.dataTransfer.setData("text/plain", cfg.config_id);
          e.dataTransfer.setData("application/x-chassis-config", cfg.config_id);
        }}
        onDragEndCard={clearAllDrag}
        onToggleLaunch={
          roleOverride && props.onToggleLaunchRole
            ? (cfg, loaded) => props.onToggleLaunchRole!(roleOverride, cfg, loaded)
            : props.onToggleLaunch
        }
      />
    );
  };

  const doPin = async (roleId: string, configId: string) => {
    if (!props.onPinToRole) return;
    setBusy(`${roleId}:${configId}`);
    try {
      await props.onPinToRole(roleId, configId);
    } catch (e) {
      props.onToast?.(`Pin failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(null);
    }
  };

  const doUnpin = async (roleId: string) => {
    if (!props.onUnpinRole) return;
    setBusy(`unpin:${roleId}`);
    try {
      await props.onUnpinRole(roleId);
    } catch (e) {
      props.onToast?.(`Unpin failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(null);
    }
  };

  const doToggleTag = async (config: RunConfig, roleId: string, add: boolean) => {
    if (!props.onToggleConfigTag) return;
    setBusy(`tag:${roleId}:${config.config_id}`);
    try {
      await props.onToggleConfigTag(config, roleId, add);
    } catch {
      // toast handled by App
    } finally {
      setBusy(null);
    }
  };

  const openPicker = (role: ApiRole, mode: "pin" | "bench") => {
    setPickerSearch("");
    setPicker({ role, mode });
  };

  const updateRoleForm = (patch: Partial<ApiRole>) =>
    setRoleForm((prev) => (prev ? { ...prev, role: { ...prev.role, ...patch } } : prev));

  const openNewRole = () => {
    setRoleFormError(null);
    setRoleForm({
      isNew: true,
      role: {
        id: "",
        label: "",
        color: ROLE_PALETTE[apiRoles.length % ROLE_PALETTE.length],
        desc: "",
        config_id: null,
      },
    });
  };

  const openEditRole = (role: ApiRole) => {
    setRoleFormError(null);
    setRoleForm({ isNew: false, role: { ...role } });
  };

  const submitRoleForm = async () => {
    if (!roleForm) return;
    try {
      await (roleForm.isNew
        ? props.onCreateRole?.(roleForm.role)
        : props.onUpdateRole?.(roleForm.role));
      setRoleForm(null);
      setRoleFormError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setRoleFormError(msg);
      props.onToast?.(`Save role failed: ${msg}`);
    }
  };

  const hasActiveFilters =
    tagFilter !== "all" ||
    familyFilter !== "all" ||
    engineFilter !== "all" ||
    gpuFilter !== "all" ||
    statusFilter !== "all" ||
    search.trim().length > 0;

  const resetFilters = () => {
    setTagFilter("all");
    setFamilyFilter("all");
    setEngineFilter("all");
    setGpuFilter("all");
    setStatusFilter("all");
    setSearch("");
  };

  const filteredAndSortedConfigs = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = configs.filter((c) => {
      if (tagFilter === "starred" && !c.starred) return false;
      if (
        tagFilter !== "all" &&
        tagFilter !== "starred" &&
        !(c.tags ?? []).some((t) => t.toLowerCase() === tagFilter.toLowerCase()) &&
        !rolesFor(c.config_id).some((r) => r.id.toLowerCase() === tagFilter.toLowerCase())
      ) {
        return false;
      }
      if (familyFilter !== "all") {
        const fam = familyByArtifact.get(c.artifact_id);
        if (!fam || fam.family_id !== familyFilter) return false;
      }
      if (engineFilter !== "all" && c.engine_component !== engineFilter) return false;
      const gCount = Math.max(1, c.placement.gpus.length);
      if (gpuFilter === "single" && gCount !== 1) return false;
      if (gpuFilter === "multi" && gCount < 2) return false;
      if (statusFilter !== "all") {
        const h = helpers(c);
        if (statusFilter === "running" && !h.isLoaded && !h.isLoading) return false;
        if (statusFilter === "benchmarked" && h.measuredDecodeTps == null) return false;
        if (statusFilter === "unbenched" && h.measuredDecodeTps != null) return false;
      }
      if (q) {
        const fam = familyByArtifact.get(c.artifact_id);
        const hay =
          `${c.display_name ?? ""} ${c.config_id} ${fam?.name ?? ""} ${c.engine_component} ${(c.tags ?? []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const dir = sortDir === "asc" ? 1 : -1;
    return [...filtered].sort((a, b) => {
      if (sortKey === "default") {
        if (a.starred !== b.starred) return a.starred ? -1 : 1;
        return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
      }
      if (sortKey === "name") {
        return dir * (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
      }
      if (sortKey === "speed") {
        const ha = helpers(a).measuredDecodeTps;
        const hb = helpers(b).measuredDecodeTps;
        if (ha == null && hb == null) return 0;
        if (ha == null) return 1;
        if (hb == null) return -1;
        return dir * (ha - hb);
      }
      if (sortKey === "context") {
        return dir * (a.runtime.n_ctx - b.runtime.n_ctx);
      }
      if (sortKey === "reasoning") {
        const ra = REASONING_RANK[(a.reasoning_mode || "off").toLowerCase()] ?? 0;
        const rb = REASONING_RANK[(b.reasoning_mode || "off").toLowerCase()] ?? 0;
        if (ra !== rb) return dir * (ra - rb);
        return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
      }
      if (sortKey === "size") {
        const sa = artifacts.find((x) => x.artifact_id === a.artifact_id)?.size_bytes ?? 0;
        const sb = artifacts.find((x) => x.artifact_id === b.artifact_id)?.size_bytes ?? 0;
        return dir * (sa - sb);
      }
      return 0;
    });
  }, [
    configs,
    tagFilter,
    familyFilter,
    engineFilter,
    gpuFilter,
    statusFilter,
    search,
    sortKey,
    sortDir,
    familyByArtifact,
    artifacts,
    matrixRows,
    modelStates,
    apiRoles,
  ]);

  const roleFormEnabled = configs.filter((c) => c.enabled);

  // Candidates for the Config Picker overlay
  const pickerCandidates = useMemo(() => {
    if (!picker) return [];
    const roleIdLower = picker.role.id.toLowerCase();
    const q = pickerSearch.trim().toLowerCase();
    return configs
      .filter((c) => {
        if (!c.enabled) return false;
        if (c.config_id === picker.role.config_id) return false;
        if (
          picker.mode === "bench" &&
          (c.tags ?? []).some((t) => t.toLowerCase() === roleIdLower)
        ) {
          return false;
        }
        if (
          q &&
          !`${c.display_name ?? ""} ${c.config_id} ${c.engine_component} ${(c.tags ?? []).join(" ")}`
            .toLowerCase()
            .includes(q)
        ) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        const aTagged = (a.tags ?? []).some((t) => t.toLowerCase() === roleIdLower) ? 1 : 0;
        const bTagged = (b.tags ?? []).some((t) => t.toLowerCase() === roleIdLower) ? 1 : 0;
        if (aTagged !== bTagged) return bTagged - aTagged;
        if (a.starred !== b.starred) return a.starred ? -1 : 1;
        return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
      });
  }, [configs, picker, pickerSearch]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1 max-w-3xl">
          <h1 className="text-xl font-semibold tracking-tight">Launchpad</h1>
          <div className="text-xs text-[var(--ch-muted)] space-y-0.5 leading-relaxed">
            <p>
              <strong className="text-[var(--ch-fg)] font-medium">API Roles</strong> are stable
              model names (like <code>coding</code> or <code>chatting</code>) that your apps
              connect to — swap the model behind a role anytime without reconfiguring your clients.
            </p>
            <p>
              <strong className="text-[var(--ch-fg)] font-medium">Configs</strong> are saved
              runnable model setups (quant, engine, context size, GPUs, and sampler settings) that
              you can launch directly or slot into an API Role.
            </p>
          </div>
        </div>
        <div className="flex gap-2 shrink-0">
          <button
            type="button"
            onClick={openNewRole}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn-primary cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" /> New API Role
          </button>
          <button
            type="button"
            onClick={props.onGoToModels}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" /> New Config
          </button>
        </div>
      </div>

      {/* API Roles: Stacked Full-Width Modules */}
      <section className="space-y-4">
        <h2 className="text-sm font-semibold tracking-tight">
          API Roles <span className="text-xs text-[var(--ch-muted)]">{apiRoles.length}</span>
        </h2>

        {apiRoles.length === 0 ? (
          <div className="ch-card rounded-xl p-8 text-center text-xs text-[var(--ch-muted)]">
            No API Roles yet. Create one to get a launchable client endpoint.
          </div>
        ) : (
          <div className="space-y-4">
            {apiRoles.map((role) => {
              const roleCol = resolveRoleColor(role.color);
              const bound = role.config_id
                ? configs.find((c) => c.config_id === role.config_id)
                : undefined;
              const roleIdLower = role.id.toLowerCase();
              const bf = getBenchFilter(role.id);
              const q = bf.search.trim().toLowerCase();
              const activeBenchFilterCount =
                (bf.family !== "all" ? 1 : 0) +
                (bf.engine !== "all" ? 1 : 0) +
                (bf.gpu !== "all" ? 1 : 0) +
                (bf.status !== "all" ? 1 : 0);
              const hasBenchFilterOrSearch = activeBenchFilterCount > 0 || q.length > 0;
              const customOrder = benchOrder[role.id] ?? [];
              const orderRank = new Map(customOrder.map((cid, idx) => [cid, idx]));

              // Only show configs explicitly tagged with this role (sorted by persisted bench order first)
              const allTaggedForRole = configs
                .filter(
                  (c) =>
                    c.enabled &&
                    c.config_id !== role.config_id &&
                    (c.tags ?? []).some((t) => t.toLowerCase() === roleIdLower),
                )
                .sort((a, b) => {
                  const ra = orderRank.get(a.config_id);
                  const rb = orderRank.get(b.config_id);
                  if (ra !== undefined && rb !== undefined) return ra - rb;
                  if (ra !== undefined) return -1;
                  if (rb !== undefined) return 1;
                  if (a.starred !== b.starred) return a.starred ? -1 : 1;
                  return (a.display_name || a.config_id).localeCompare(
                    b.display_name || b.config_id,
                  );
                });

              const canDragBenchRows = !hasBenchFilterOrSearch && bf.sortKey === "default";

              const visibleBench = (() => {
                const filtered = allTaggedForRole.filter((c) => {
                  if (bf.family !== "all") {
                    const fam = familyByArtifact.get(c.artifact_id);
                    if (!fam || fam.family_id !== bf.family) return false;
                  }
                  if (bf.engine !== "all" && c.engine_component !== bf.engine) return false;
                  const gCount = Math.max(1, c.placement.gpus.length);
                  if (bf.gpu === "single" && gCount !== 1) return false;
                  if (bf.gpu === "multi" && gCount < 2) return false;
                  if (bf.status !== "all") {
                    const h = helpers(c);
                    if (bf.status === "running" && !h.isLoaded && !h.isLoading) return false;
                    if (bf.status === "benchmarked" && h.measuredDecodeTps == null) return false;
                    if (bf.status === "unbenched" && h.measuredDecodeTps != null) return false;
                  }
                  if (q) {
                    const fam = familyByArtifact.get(c.artifact_id);
                    const hay =
                      `${c.display_name ?? ""} ${c.config_id} ${fam?.name ?? ""} ${c.engine_component} ${(c.tags ?? []).join(" ")}`.toLowerCase();
                    if (!hay.includes(q)) return false;
                  }
                  return true;
                });

                if (bf.sortKey === "default") return filtered;
                const dir = bf.sortDir === "asc" ? 1 : -1;
                return [...filtered].sort((a, b) => {
                  if (bf.sortKey === "name") {
                    return (
                      dir *
                      (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id)
                    );
                  }
                  if (bf.sortKey === "speed") {
                    const ha = helpers(a).measuredDecodeTps;
                    const hb = helpers(b).measuredDecodeTps;
                    if (ha == null && hb == null) return 0;
                    if (ha == null) return 1;
                    if (hb == null) return -1;
                    return dir * (ha - hb);
                  }
                  if (bf.sortKey === "context") {
                    return dir * (a.runtime.n_ctx - b.runtime.n_ctx);
                  }
                  if (bf.sortKey === "reasoning") {
                    const ra = REASONING_RANK[(a.reasoning_mode || "off").toLowerCase()] ?? 0;
                    const rb = REASONING_RANK[(b.reasoning_mode || "off").toLowerCase()] ?? 0;
                    if (ra !== rb) return dir * (ra - rb);
                    return (a.display_name || a.config_id).localeCompare(
                      b.display_name || b.config_id,
                    );
                  }
                  if (bf.sortKey === "size") {
                    const sa = artifacts.find((x) => x.artifact_id === a.artifact_id)?.size_bytes ?? 0;
                    const sb = artifacts.find((x) => x.artifact_id === b.artifact_id)?.size_bytes ?? 0;
                    return dir * (sa - sb);
                  }
                  return 0;
                });
              })();

              const isDraggingRole = drag?.kind === "role" && drag.roleId === role.id;
              const dropBefore =
                drag?.kind === "role" &&
                roleDropOver?.id === role.id &&
                roleDropOver.pos === "before" &&
                drag.roleId !== role.id;
              const dropAfter =
                drag?.kind === "role" &&
                roleDropOver?.id === role.id &&
                roleDropOver.pos === "after" &&
                drag.roleId !== role.id;

              const canDropOnSlot =
                (drag?.kind === "config" && drag.configId !== role.config_id) ||
                (drag?.kind === "bench" && drag.configId !== role.config_id);
              const isSlotDropActive = slotDropRoleId === role.id && canDropOnSlot;

              const canDropOnBench =
                drag?.kind === "config" && drag.configId !== role.config_id;
              const isBenchDropActive = benchDropRoleId === role.id && canDropOnBench;

              return (
                <div key={role.id} className="relative">
                  {dropBefore && (
                    <div
                      className="absolute -top-2.5 inset-x-0 h-1 rounded-full z-10 pointer-events-none"
                      style={{ backgroundColor: "var(--ch-accent)" }}
                    />
                  )}
                  <article
                    ref={(el) => {
                      roleArticleRefs.current[role.id] = el;
                    }}
                    onDragOver={(e) => {
                      if (!drag || drag.kind !== "role" || drag.roleId === role.id) return;
                      e.preventDefault();
                      e.dataTransfer.dropEffect = "move";
                      const rect = e.currentTarget.getBoundingClientRect();
                      const pos: "before" | "after" =
                        e.clientY < rect.top + rect.height / 2 ? "before" : "after";
                      setRoleDropOver((cur) =>
                        cur?.id === role.id && cur.pos === pos ? cur : { id: role.id, pos },
                      );
                    }}
                    onDragLeave={(e) => {
                      if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                        setRoleDropOver((cur) => (cur?.id === role.id ? null : cur));
                      }
                    }}
                    onDrop={(e) => {
                      if (!drag || drag.kind !== "role") return;
                      e.preventDefault();
                      const pos = roleDropOver?.id === role.id ? roleDropOver.pos : "after";
                      handleDropRole(role.id, pos);
                      clearAllDrag();
                    }}
                    className={`ch-card rounded-xl transition-opacity ${
                      isDraggingRole ? "opacity-50" : ""
                    }`}
                    style={{ borderTop: `5px solid ${roleCol}` }}
                  >
                    {/* Unified Aligned Top Bar: Draggable to reorder API Roles */}
                    <div
                      draggable={apiRoles.length > 1}
                      onDragStart={(e) => {
                        const target = e.target as HTMLElement | null;
                        if (target?.closest("button, input, select, a, [data-no-drag]")) {
                          e.preventDefault();
                          return;
                        }
                        setDrag({ kind: "role", roleId: role.id });
                        e.dataTransfer.effectAllowed = "move";
                        e.dataTransfer.setData("text/plain", role.id);
                        const articleEl = roleArticleRefs.current[role.id];
                        if (articleEl) {
                          e.dataTransfer.setDragImage(articleEl, 24, 20);
                        }
                      }}
                      onDragEnd={clearAllDrag}
                      title={
                        apiRoles.length > 1 ? "Drag header bar to reorder API Roles" : undefined
                      }
                      className={`grid grid-cols-1 lg:grid-cols-[minmax(360px,460px)_1fr] border-b ch-divider select-none ${
                        apiRoles.length > 1 ? "cursor-grab active:cursor-grabbing" : ""
                      }`}
                    >
                      {/* Left Header Cell */}
                      <div
                        className="h-11 px-4 rounded-t-[7px] lg:rounded-tr-none flex items-center justify-between gap-2 min-w-0"
                        style={{
                          backgroundColor: `color-mix(in srgb, ${roleCol} 8%, transparent)`,
                        }}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          {apiRoles.length > 1 && (
                            <GripVertical className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0 opacity-70" />
                          )}
                          <div className="flex items-baseline gap-2 min-w-0">
                            <h3 className="text-sm font-semibold tracking-tight shrink-0">
                              {role.label}
                            </h3>
                            {role.desc && (
                              <span
                                className="text-xs text-[var(--ch-muted)] truncate"
                                title={role.desc}
                              >
                                {role.desc}
                              </span>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {bound && (
                            <button
                              type="button"
                              disabled={busy === `unpin:${role.id}`}
                              onClick={() => void doUnpin(role.id)}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] ch-btn-ghost cursor-pointer"
                              title={`Unpin ${bound.display_name || bound.config_id} from ${role.label}`}
                            >
                              <Unlink className="w-3 h-3" />
                              <span>Unpin</span>
                            </button>
                          )}
                          <button
                            type="button"
                            aria-label={`Edit ${role.label}`}
                            onClick={() => openEditRole(role)}
                            className="p-1.5 rounded-lg ch-btn-ghost cursor-pointer"
                            title={`Edit ${role.label}`}
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            aria-label={`Delete ${role.label}`}
                            onClick={() => setConfirmDelete(role.id)}
                            className="p-1.5 rounded-lg ch-btn-ghost text-[var(--ch-err)] cursor-pointer"
                            title={`Delete ${role.label}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Right Header Cell — exact same single-line height with Sort, Filters popover, Search & Add */}
                      <div
                        className="h-11 px-3.5 lg:rounded-tr-[7px] border-t lg:border-t-0 lg:border-l ch-divider flex items-center justify-between gap-2 min-w-0"
                        style={{
                          backgroundColor:
                            "color-mix(in srgb, var(--ch-surface) 65%, var(--ch-card))",
                        }}
                      >
                        <div className="flex items-center gap-1.5 shrink-0">
                          <span className="text-xs font-semibold tracking-tight">Swap Bench</span>
                          <span className="text-[11px] font-mono text-[var(--ch-muted)]">
                            {hasBenchFilterOrSearch
                              ? `${visibleBench.length}/${allTaggedForRole.length}`
                              : allTaggedForRole.length}
                          </span>
                        </div>

                        <div className="flex items-center gap-1.5 min-w-0" data-no-drag>
                          {/* Compact Sort */}
                          <div className="flex items-center gap-0.5 shrink-0">
                            <select
                              aria-label={`Sort ${role.label} swap bench`}
                              value={bf.sortKey}
                              onChange={(e) => {
                                const nextKey = e.target.value as SortKey;
                                patchBenchFilter(role.id, {
                                  sortKey: nextKey,
                                  sortDir: nextKey === "name" ? "asc" : "desc",
                                });
                              }}
                              className="rounded-md border px-1.5 py-1 text-[11px] ch-btn cursor-pointer"
                            >
                              <option value="default">Sort: Custom</option>
                              <option value="speed">Speed</option>
                              <option value="context">Context</option>
                              <option value="reasoning">Reasoning</option>
                              <option value="size">Size</option>
                              <option value="name">Name</option>
                            </select>
                            {bf.sortKey !== "default" && (
                              <button
                                type="button"
                                onClick={() =>
                                  patchBenchFilter(role.id, {
                                    sortDir: bf.sortDir === "desc" ? "asc" : "desc",
                                  })
                                }
                                className="p-1 rounded-md ch-btn cursor-pointer"
                                title={bf.sortDir === "desc" ? "Descending" : "Ascending"}
                                aria-label={`Toggle ${role.label} swap bench sort direction`}
                              >
                                {bf.sortDir === "desc" ? (
                                  <ArrowDownWideNarrow className="w-3 h-3" />
                                ) : (
                                  <ArrowUpNarrowWide className="w-3 h-3" />
                                )}
                              </button>
                            )}
                          </div>

                          {/* Compact Filters Popover */}
                          <div className="relative shrink-0">
                            <button
                              type="button"
                              onClick={() =>
                                setOpenBenchFilterRoleId((cur) =>
                                  cur === role.id ? null : role.id,
                                )
                              }
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] ch-btn cursor-pointer"
                              style={
                                activeBenchFilterCount > 0
                                  ? {
                                      borderColor:
                                        "color-mix(in srgb, var(--ch-accent) 60%, var(--ch-border))",
                                      color: "var(--ch-accent)",
                                    }
                                  : undefined
                              }
                              title={`Filter ${role.label} swap bench`}
                            >
                              <Filter className="w-3 h-3" />
                              <span className="hidden sm:inline">Filters</span>
                              {activeBenchFilterCount > 0 && (
                                <span className="font-mono text-[10px] font-semibold">
                                  ({activeBenchFilterCount})
                                </span>
                              )}
                            </button>

                            {openBenchFilterRoleId === role.id && (
                              <div
                                className="absolute right-0 top-full mt-1.5 z-40 w-60 rounded-xl border ch-divider p-3 shadow-2xl space-y-2.5 text-xs"
                                style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
                              >
                                <div className="flex items-center justify-between">
                                  <span className="font-semibold text-[11px]">
                                    Filter Swap Bench
                                  </span>
                                  <div className="flex items-center gap-1">
                                    {activeBenchFilterCount > 0 && (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          patchBenchFilter(role.id, {
                                            family: "all",
                                            engine: "all",
                                            gpu: "all",
                                            status: "all",
                                          })
                                        }
                                        className="text-[10px] underline text-[var(--ch-muted)] hover:text-[var(--ch-fg)] cursor-pointer"
                                      >
                                        Reset
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      onClick={() => setOpenBenchFilterRoleId(null)}
                                      className="p-0.5 rounded ch-btn-ghost cursor-pointer"
                                      aria-label="Close swap bench filters"
                                    >
                                      <X className="w-3.5 h-3.5" />
                                    </button>
                                  </div>
                                </div>

                                <label className="block space-y-1">
                                  <span className="text-[10px] text-[var(--ch-muted)]">
                                    Model Family
                                  </span>
                                  <select
                                    value={bf.family}
                                    onChange={(e) =>
                                      patchBenchFilter(role.id, { family: e.target.value })
                                    }
                                    className="w-full rounded-md border px-2 py-1 text-xs ch-btn cursor-pointer"
                                  >
                                    <option value="all">All families</option>
                                    {availableFamilies.map(([fid, fname]) => (
                                      <option key={fid} value={fid}>
                                        {fname}
                                      </option>
                                    ))}
                                  </select>
                                </label>

                                <label className="block space-y-1">
                                  <span className="text-[10px] text-[var(--ch-muted)]">Engine</span>
                                  <select
                                    value={bf.engine}
                                    onChange={(e) =>
                                      patchBenchFilter(role.id, { engine: e.target.value })
                                    }
                                    className="w-full rounded-md border px-2 py-1 text-xs ch-btn font-mono cursor-pointer"
                                  >
                                    <option value="all">All engines</option>
                                    {availableEngines.map((eng) => (
                                      <option key={eng} value={eng}>
                                        {eng}
                                      </option>
                                    ))}
                                  </select>
                                </label>

                                <div className="grid grid-cols-2 gap-2">
                                  <label className="block space-y-1">
                                    <span className="text-[10px] text-[var(--ch-muted)]">GPUs</span>
                                    <select
                                      value={bf.gpu}
                                      onChange={(e) =>
                                        patchBenchFilter(role.id, {
                                          gpu: e.target.value as GpuFilter,
                                        })
                                      }
                                      className="w-full rounded-md border px-1.5 py-1 text-xs ch-btn cursor-pointer"
                                    >
                                      <option value="all">All</option>
                                      <option value="single">Single</option>
                                      <option value="multi">Multi</option>
                                    </select>
                                  </label>

                                  <label className="block space-y-1">
                                    <span className="text-[10px] text-[var(--ch-muted)]">
                                      Status
                                    </span>
                                    <select
                                      value={bf.status}
                                      onChange={(e) =>
                                        patchBenchFilter(role.id, {
                                          status: e.target.value as StatusFilter,
                                        })
                                      }
                                      className="w-full rounded-md border px-1.5 py-1 text-xs ch-btn cursor-pointer"
                                    >
                                      <option value="all">All</option>
                                      <option value="running">Running</option>
                                      <option value="benchmarked">Benched</option>
                                      <option value="unbenched">Unbenched</option>
                                    </select>
                                  </label>
                                </div>
                              </div>
                            )}
                          </div>

                          {/* Compact Search */}
                          <label className="hidden sm:flex items-center gap-1 w-28 xl:w-36 rounded-md border px-2 ch-btn min-w-0">
                            <Search className="w-3 h-3 text-[var(--ch-muted)] shrink-0" />
                            <input
                              value={bf.search}
                              onChange={(e) =>
                                patchBenchFilter(role.id, { search: e.target.value })
                              }
                              placeholder="Search…"
                              className="bg-transparent outline-none text-[11px] w-full py-1"
                            />
                          </label>

                          <button
                            type="button"
                            onClick={() => openPicker(role, "bench")}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] ch-btn shrink-0 cursor-pointer"
                            title={`Add a config to ${role.label} swap bench`}
                          >
                            <Plus className="w-3 h-3" />
                            <span>Add</span>
                          </button>
                        </div>
                      </div>
                    </div>

                    {/* Body Grid: Left Solid Role-Colored Slot Well | Right Connected Swap Bench */}
                    <div className="grid grid-cols-1 lg:grid-cols-[minmax(360px,460px)_1fr]">
                      {/* Left Side: Solid Role-Colored Bay Backdrop + Drop Zone for ConfigCard / Bench Row */}
                      <div
                        className="relative p-4 lg:rounded-bl-[11px] flex flex-col justify-center gap-3 min-w-0 min-h-[296px] transition"
                        style={{
                          backgroundColor: roleCol,
                          outline: isSlotDropActive ? "2px solid var(--ch-fg)" : undefined,
                          outlineOffset: isSlotDropActive ? "-3px" : undefined,
                        }}
                        onDragOver={(e) => {
                          if (!canDropOnSlot) return;
                          e.preventDefault();
                          e.dataTransfer.dropEffect = "move";
                          setSlotDropRoleId(role.id);
                        }}
                        onDragLeave={(e) => {
                          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                            setSlotDropRoleId((cur) => (cur === role.id ? null : cur));
                          }
                        }}
                        onDrop={(e) => {
                          if (!canDropOnSlot || !drag) return;
                          if (drag.kind !== "config" && drag.kind !== "bench") return;
                          e.preventDefault();
                          e.stopPropagation();
                          void doPin(role.id, drag.configId);
                          clearAllDrag();
                        }}
                      >
                        {isSlotDropActive && (
                          <div
                            className="pointer-events-none absolute inset-2 z-20 rounded-xl border-2 border-dashed flex items-center justify-center text-xs font-semibold shadow-lg"
                            style={{
                              backgroundColor: "color-mix(in srgb, var(--ch-bg) 82%, transparent)",
                              borderColor: "var(--ch-fg)",
                              color: "var(--ch-fg)",
                            }}
                          >
                            Drop to pin to {role.label}
                          </div>
                        )}

                        {confirmDelete === role.id && (
                          <div
                            className="flex items-center justify-between gap-2 rounded-lg border ch-divider px-3 py-2 text-xs shadow-sm"
                            style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
                          >
                            <span>
                              Delete role <code>{role.id}</code>?
                            </span>
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                className="ch-btn-primary px-2.5 py-1 rounded-lg font-medium cursor-pointer"
                                onClick={() => {
                                  void props.onDeleteRole?.(role.id);
                                  setConfirmDelete(null);
                                }}
                              >
                                Delete
                              </button>
                              <button
                                type="button"
                                className="ch-btn px-2.5 py-1 rounded-lg cursor-pointer"
                                onClick={() => setConfirmDelete(null)}
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        )}

                        {bound ? (
                          <div className="rounded-xl shadow-md">{renderCard(bound, role)}</div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => openPicker(role, "pin")}
                            className="flex-1 min-h-[264px] rounded-xl border p-4 flex flex-col items-center justify-center text-center gap-2 transition cursor-pointer group shadow-inner hover:brightness-105"
                            style={{
                              backgroundColor: "color-mix(in srgb, var(--ch-bg) 86%, transparent)",
                              borderColor: EMPTY_SLOT_BORDER,
                              color: "var(--ch-fg)",
                            }}
                          >
                            <span
                              className="w-9 h-9 rounded-full flex items-center justify-center border transition-transform group-hover:scale-105"
                              style={{
                                backgroundColor: "var(--ch-card)",
                                borderColor: EMPTY_SLOT_BORDER,
                              }}
                            >
                              <Plus className="w-4 h-4 text-[var(--ch-fg)]" />
                            </span>
                            <div className="text-xs font-semibold">Empty {role.label} Slot</div>
                            <p className="text-[11px] text-[var(--ch-muted)] max-w-xs">
                              Click to choose a Config or drag one here to pin for{" "}
                              <code>{role.id}</code>
                            </p>
                          </button>
                        )}
                      </div>

                      {/* Right Side: Connected 5-Slot Swap Bench + Drop Zone for ConfigCard */}
                      <div
                        className="relative border-t lg:border-t-0 lg:border-l ch-divider rounded-b-[11px] lg:rounded-bl-none lg:rounded-br-[11px] overflow-hidden flex flex-col min-w-0 min-h-[296px] transition"
                        style={{
                          backgroundColor:
                            "color-mix(in srgb, var(--ch-surface) 55%, var(--ch-card))",
                          outline: isBenchDropActive ? "2px dashed var(--ch-accent)" : undefined,
                          outlineOffset: isBenchDropActive ? "-3px" : undefined,
                        }}
                        onDragOver={(e) => {
                          if (!canDropOnBench) return;
                          e.preventDefault();
                          e.dataTransfer.dropEffect = "copy";
                          setBenchDropRoleId(role.id);
                        }}
                        onDragLeave={(e) => {
                          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                            setBenchDropRoleId((cur) => (cur === role.id ? null : cur));
                          }
                        }}
                        onDrop={(e) => {
                          if (!canDropOnBench || !drag || drag.kind !== "config") return;
                          e.preventDefault();
                          e.stopPropagation();
                          const targetCfg = configs.find((c) => c.config_id === drag.configId);
                          if (targetCfg) {
                            void doToggleTag(targetCfg, role.id, true);
                          }
                          clearAllDrag();
                        }}
                      >
                        {isBenchDropActive && (
                          <div
                            className="pointer-events-none absolute inset-2 z-20 rounded-xl border-2 border-dashed flex items-center justify-center text-xs font-semibold"
                            style={{
                              backgroundColor: "color-mix(in srgb, var(--ch-bg) 82%, transparent)",
                              borderColor: "var(--ch-accent)",
                              color: "var(--ch-accent)",
                            }}
                          >
                            Drop to add to {role.label} Swap Bench
                          </div>
                        )}

                        {visibleBench.length === 0 && hasBenchFilterOrSearch ? (
                          <div className="flex-1 flex flex-col items-center justify-center gap-2 px-4 py-8 text-center text-xs text-[var(--ch-muted)]">
                            <div>No tagged Configs match the current filters.</div>
                            <button
                              type="button"
                              onClick={() => patchBenchFilter(role.id, DEFAULT_BENCH_FILTER)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md ch-btn text-[11px] cursor-pointer"
                            >
                              <RotateCcw className="w-3 h-3" /> Reset filters
                            </button>
                          </div>
                        ) : (
                          /* Spaced 5-Slot Rack: individual rounded slot cards (populated + remaining empty up to 5) */
                          <div
                            className={`p-3 flex-1 flex flex-col gap-2 ${
                              visibleBench.length > EMPTY_BENCH_SLOTS
                                ? "max-h-[296px] overflow-y-auto"
                                : ""
                            }`}
                          >
                            {visibleBench.map((c) => {
                              const candArtifact = artifacts.find(
                                (a) => a.artifact_id === c.artifact_id,
                              );
                              const gpuCount = Math.max(1, c.placement.gpus.length);
                              const isSwapping = busy === `${role.id}:${c.config_id}`;
                              const isRemoving = busy === `tag:${role.id}:${c.config_id}`;
                              const isDraggingRow =
                                drag?.kind === "bench" &&
                                drag.roleId === role.id &&
                                drag.configId === c.config_id;
                              const rowDropBefore =
                                drag?.kind === "bench" &&
                                drag.roleId === role.id &&
                                drag.configId !== c.config_id &&
                                benchRowDrop?.roleId === role.id &&
                                benchRowDrop.configId === c.config_id &&
                                benchRowDrop.pos === "before";
                              const rowDropAfter =
                                drag?.kind === "bench" &&
                                drag.roleId === role.id &&
                                drag.configId !== c.config_id &&
                                benchRowDrop?.roleId === role.id &&
                                benchRowDrop.configId === c.config_id &&
                                benchRowDrop.pos === "after";

                              return (
                                <div
                                  key={c.config_id}
                                  draggable={canDragBenchRows}
                                  onDragStart={(e) => {
                                    const target = e.target as HTMLElement | null;
                                    if (target?.closest("button, input, select, a")) {
                                      e.preventDefault();
                                      return;
                                    }
                                    e.stopPropagation();
                                    setDrag({
                                      kind: "bench",
                                      roleId: role.id,
                                      configId: c.config_id,
                                    });
                                    e.dataTransfer.effectAllowed = "move";
                                    e.dataTransfer.setData("text/plain", c.config_id);
                                  }}
                                  onDragEnd={clearAllDrag}
                                  onDragOver={(e) => {
                                    if (
                                      !drag ||
                                      drag.kind !== "bench" ||
                                      drag.roleId !== role.id ||
                                      drag.configId === c.config_id
                                    ) {
                                      return;
                                    }
                                    e.preventDefault();
                                    e.stopPropagation();
                                    e.dataTransfer.dropEffect = "move";
                                    const rect = e.currentTarget.getBoundingClientRect();
                                    const pos: "before" | "after" =
                                      e.clientY < rect.top + rect.height / 2 ? "before" : "after";
                                    setBenchRowDrop((cur) =>
                                      cur?.roleId === role.id &&
                                      cur.configId === c.config_id &&
                                      cur.pos === pos
                                        ? cur
                                        : { roleId: role.id, configId: c.config_id, pos },
                                    );
                                  }}
                                  onDragLeave={(e) => {
                                    if (
                                      !e.currentTarget.contains(e.relatedTarget as Node | null)
                                    ) {
                                      setBenchRowDrop((cur) =>
                                        cur?.roleId === role.id && cur.configId === c.config_id
                                          ? null
                                          : cur,
                                      );
                                    }
                                  }}
                                  onDrop={(e) => {
                                    if (
                                      !drag ||
                                      drag.kind !== "bench" ||
                                      drag.roleId !== role.id
                                    ) {
                                      return;
                                    }
                                    e.preventDefault();
                                    e.stopPropagation();
                                    const pos =
                                      benchRowDrop?.roleId === role.id &&
                                      benchRowDrop.configId === c.config_id
                                        ? benchRowDrop.pos
                                        : "after";
                                    handleDropBenchReorder(
                                      role.id,
                                      allTaggedForRole,
                                      c.config_id,
                                      pos,
                                    );
                                    clearAllDrag();
                                  }}
                                  className={`relative min-h-[48px] shrink-0 rounded-lg border ch-divider ch-card px-3 py-1.5 flex items-center justify-between gap-2.5 text-xs hover:brightness-105 transition select-none ${
                                    canDragBenchRows ? "cursor-grab active:cursor-grabbing" : ""
                                  } ${isDraggingRow ? "opacity-45" : ""}`}
                                >
                                  {rowDropBefore && (
                                    <div
                                      className="absolute -top-1.5 inset-x-1 h-0.5 rounded-full pointer-events-none"
                                      style={{ backgroundColor: "var(--ch-accent)" }}
                                    />
                                  )}
                                  {rowDropAfter && (
                                    <div
                                      className="absolute -bottom-1.5 inset-x-1 h-0.5 rounded-full pointer-events-none"
                                      style={{ backgroundColor: "var(--ch-accent)" }}
                                    />
                                  )}

                                  <div className="flex items-center gap-2 min-w-0 flex-1">
                                    {canDragBenchRows && (
                                      <GripVertical className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0 opacity-60" />
                                    )}
                                    <div className="min-w-0 flex-1 space-y-0.5">
                                      <div className="flex items-center gap-1.5 min-w-0">
                                        {c.starred && (
                                          <Star
                                            className="w-3 h-3 shrink-0"
                                            style={{ color: "var(--ch-accent)" }}
                                            fill="currentColor"
                                          />
                                        )}
                                        <button
                                          type="button"
                                          onClick={() => props.onInspectConfig(c.config_id)}
                                          className="font-medium truncate text-left hover:underline cursor-pointer"
                                          title="Open Config settings"
                                        >
                                          {c.display_name || c.config_id}
                                        </button>
                                      </div>
                                      <div className="flex items-center gap-1.5 flex-wrap text-[11px] text-[var(--ch-muted)] font-mono tnum">
                                        {candArtifact?.quant && (
                                          <span>{candArtifact.quant} ·</span>
                                        )}
                                        <span className="truncate">{c.engine_component}</span>
                                        <span>· {fmtCtx(c.runtime.n_ctx)}</span>
                                        <span>
                                          · {gpuCount} GPU{gpuCount > 1 ? "s" : ""}
                                        </span>
                                      </div>
                                    </div>
                                  </div>

                                  <div className="flex items-center gap-1.5 shrink-0">
                                    <button
                                      type="button"
                                      disabled={isSwapping}
                                      onClick={() => void doPin(role.id, c.config_id)}
                                      className="px-2.5 py-1 rounded-md ch-btn font-medium text-xs cursor-pointer"
                                    >
                                      {isSwapping ? "Swapping…" : bound ? "Swap In" : "Pin"}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isRemoving}
                                      onClick={() => void doToggleTag(c, role.id, false)}
                                      className="p-1 rounded-md ch-btn-ghost cursor-pointer"
                                      title={`Remove ${role.id} tag from this Config`}
                                      aria-label={`Remove ${c.display_name || c.config_id} from ${role.label} bench`}
                                    >
                                      <X className="w-3.5 h-3.5" />
                                    </button>
                                  </div>
                                </div>
                              );
                            })}

                            {/* Pad remaining slots up to 5 spaced rounded slots with role-color highlight */}
                            {!hasBenchFilterOrSearch &&
                              Array.from({
                                length: Math.max(0, EMPTY_BENCH_SLOTS - visibleBench.length),
                              }).map((_, idx) => (
                                <button
                                  key={`empty-bench-${idx}`}
                                  type="button"
                                  onClick={() => openPicker(role, "bench")}
                                  className="flex-1 min-h-[48px] w-full rounded-lg border px-4 flex items-center justify-center gap-2 text-xs text-[var(--ch-muted)] hover:text-[var(--ch-fg)] hover:brightness-110 transition cursor-pointer"
                                  style={{
                                    backgroundColor: `color-mix(in srgb, ${roleCol} 14%, var(--ch-bg))`,
                                    borderColor: EMPTY_SLOT_BORDER,
                                  }}
                                >
                                  <Plus className="w-3.5 h-3.5 shrink-0" />
                                  <span>Empty swap slot — click to add Config</span>
                                </button>
                              ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </article>
                  {dropAfter && (
                    <div
                      className="absolute -bottom-2.5 inset-x-0 h-1 rounded-full z-10 pointer-events-none"
                      style={{ backgroundColor: "var(--ch-accent)" }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Saved Configs */}
      <section ref={savedConfigsRef} className="space-y-3 scroll-mt-4">
        <div className="flex items-center justify-between gap-2.5">
          <div className="flex items-center gap-2.5">
            <h2 className="text-sm font-semibold tracking-tight">
              Saved Configs{" "}
              <span className="text-xs font-mono text-[var(--ch-muted)]">
                {hasActiveFilters
                  ? `${filteredAndSortedConfigs.length} of ${configs.length}`
                  : configs.length}
              </span>
            </h2>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[4px] text-[11px] ch-btn cursor-pointer"
                title="Reset all filters and search"
              >
                <RotateCcw className="w-3 h-3" />
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Single Horizontal Control Strip: Sort (leftmost) + Filters + Search */}
        <div className="ch-surface rounded-xl px-2.5 py-2 flex flex-wrap items-center gap-2">
          {/* Leftmost: Sort + Direction */}
          <div className="flex items-center gap-1 shrink-0">
            <select
              aria-label="Sort saved configs"
              value={sortKey}
              onChange={(e) => updateSortKey(e.target.value as SortKey)}
              className="rounded-lg border px-2.5 py-1.5 text-xs ch-btn cursor-pointer"
            >
              <option value="default">Sort: Default</option>
              <option value="speed">Sort: Speed (tok/s)</option>
              <option value="context">Sort: Context (n_ctx)</option>
              <option value="reasoning">Sort: Reasoning</option>
              <option value="size">Sort: Model Size</option>
              <option value="name">Sort: Name</option>
            </select>
            {sortKey !== "default" && (
              <button
                type="button"
                onClick={toggleSortDir}
                className="p-1.5 rounded-lg ch-btn cursor-pointer"
                title={
                  sortDir === "desc"
                    ? "Descending (click for ascending)"
                    : "Ascending (click for descending)"
                }
                aria-label="Toggle sort direction"
              >
                {sortDir === "desc" ? (
                  <ArrowDownWideNarrow className="w-3.5 h-3.5" />
                ) : (
                  <ArrowUpNarrowWide className="w-3.5 h-3.5" />
                )}
              </button>
            )}
          </div>

          <div
            className="hidden sm:block h-5 w-px"
            style={{ backgroundColor: "var(--ch-border)" }}
          />

          {/* Filters: Family, Engine, GPUs, Status */}
          {availableFamilies.length > 0 && (
            <select
              aria-label="Filter by model family"
              value={familyFilter}
              onChange={(e) => setFamilyFilter(e.target.value)}
              className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer max-w-44"
            >
              <option value="all">All families</option>
              {availableFamilies.map(([fid, fname]) => (
                <option key={fid} value={fid}>
                  {fname}
                </option>
              ))}
            </select>
          )}

          {availableEngines.length > 0 && (
            <select
              aria-label="Filter by engine"
              value={engineFilter}
              onChange={(e) => setEngineFilter(e.target.value)}
              className="rounded-lg border px-2 py-1.5 text-xs ch-btn font-mono cursor-pointer max-w-44"
            >
              <option value="all">All engines</option>
              {availableEngines.map((eng) => (
                <option key={eng} value={eng}>
                  {eng}
                </option>
              ))}
            </select>
          )}

          <select
            aria-label="Filter by GPU placement"
            value={gpuFilter}
            onChange={(e) => setGpuFilter(e.target.value as GpuFilter)}
            className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer"
          >
            <option value="all">All GPUs</option>
            <option value="single">Single GPU</option>
            <option value="multi">Multi-GPU</option>
          </select>

          <select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
            className="rounded-lg border px-2 py-1.5 text-xs ch-btn cursor-pointer"
          >
            <option value="all">All status</option>
            <option value="running">Running</option>
            <option value="benchmarked">Benchmarked</option>
            <option value="unbenched">Unbenched</option>
          </select>

          {/* Search on the same horizontal strip */}
          <label className="flex items-center gap-1.5 rounded-lg border px-2.5 ch-btn flex-1 min-w-[160px] sm:ml-auto sm:max-w-xs">
            <Search className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Configs…"
              className="bg-transparent outline-none text-xs py-1.5 w-full"
            />
          </label>
        </div>

        {/* Tag Filter Chips Row */}
        <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["all", "All"],
                ["starred", "Starred"],
              ] as [string, string][]
            ).map(([id, label]) => {
              const active = tagFilter === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTagFilter(id)}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-[4px] text-xs font-medium border transition cursor-pointer ${
                    active
                      ? "ch-card text-[var(--ch-fg)]"
                      : "border-transparent text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
                  }`}
                  style={
                    active
                      ? {
                          borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))",
                        }
                      : undefined
                  }
                >
                  {id === "starred" && (
                    <Star
                      className="w-3 h-3"
                      style={active ? { color: "var(--ch-accent)" } : undefined}
                    />
                  )}
                  {label}
                </button>
              );
            })}
            {roleTags.map((id) => {
              const matched = findRoleByTag(apiRoles, id);
              const matchedCol = matched ? resolveRoleColor(matched.color) : null;
              const active = tagFilter.toLowerCase() === id.toLowerCase();
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTagFilter(active ? "all" : id)}
                  className="inline-flex items-center px-2.5 py-1 rounded-[4px] text-xs font-medium border transition cursor-pointer"
                  style={
                    active && matchedCol
                      ? {
                          borderColor: `color-mix(in srgb, ${matchedCol} 65%, transparent)`,
                          backgroundColor: `color-mix(in srgb, ${matchedCol} 16%, var(--ch-card))`,
                          color: matchedCol,
                        }
                      : matchedCol
                        ? {
                            borderColor: `color-mix(in srgb, ${matchedCol} 34%, transparent)`,
                            color: "var(--ch-muted)",
                          }
                        : undefined
                  }
                  title={matched ? `Filter Configs tagged ${id} (${matched.label} role)` : undefined}
                >
                  {matched?.label ?? id}
                </button>
              );
            })}
            {customTags.map((id) => {
              const active = tagFilter.toLowerCase() === id.toLowerCase();
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTagFilter(active ? "all" : id)}
                  className={`inline-flex items-center px-2.5 py-1 rounded-[4px] text-xs font-medium font-mono border transition cursor-pointer ${
                    active
                      ? "ch-card text-[var(--ch-fg)]"
                      : "border ch-divider text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
                  }`}
                  style={
                    active
                      ? {
                          borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))",
                        }
                      : undefined
                  }
                >
                  {id}
                </button>
              );
            })}
        </div>

        {filteredAndSortedConfigs.length === 0 ? (
          <div className="ch-card rounded-xl p-8 text-center space-y-2 text-xs text-[var(--ch-muted)]">
            <div>No Configs match the current filters.</div>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Clear Filters
              </button>
            )}
          </div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">
            {filteredAndSortedConfigs.map((c) => renderCard(c))}
          </div>
        )}
      </section>

      {/* Config Picker Overlay (opened by clicking an empty role slot or empty bench slot) */}
      {picker && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={
            picker.mode === "pin"
              ? `Select Config for ${picker.role.label}`
              : `Add Config to ${picker.role.label} Swap Bench`
          }
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setPicker(null);
          }}
        >
          <div
            className="w-full max-w-lg ch-card rounded-xl overflow-hidden shadow-2xl flex flex-col max-h-[80vh]"
            style={{
              backgroundColor: "var(--ch-card)",
              borderTop: `4px solid ${resolveRoleColor(picker.role.color)}`,
            }}
          >
            <div className="px-5 py-3.5 border-b ch-divider flex items-center justify-between gap-3">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold truncate">
                  {picker.mode === "pin"
                    ? `Pin Config to ${picker.role.label}`
                    : `Add Config to ${picker.role.label} Bench`}
                </h3>
                <p className="text-[11px] text-[var(--ch-muted)] mt-0.5">
                  {picker.mode === "pin"
                    ? `Choose an available Config to serve under ${picker.role.id}.`
                    : `Choose a Config to tag with ${picker.role.id} for quick swapping.`}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPicker(null)}
                aria-label="Close config picker"
                className="p-1.5 rounded-lg ch-btn shrink-0 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="px-5 py-3 border-b ch-divider">
              <label className="flex items-center gap-2 rounded-lg border px-3 ch-btn">
                <Search className="w-3.5 h-3.5 text-[var(--ch-muted)] shrink-0" />
                <input
                  autoFocus
                  value={pickerSearch}
                  onChange={(e) => setPickerSearch(e.target.value)}
                  placeholder="Search available Configs by name, engine, or tag…"
                  className="bg-transparent outline-none text-xs py-1.5 w-full"
                />
              </label>
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-[var(--ch-border)]">
              {pickerCandidates.length === 0 ? (
                <div className="px-5 py-10 text-center space-y-2 text-xs text-[var(--ch-muted)]">
                  <div>
                    {picker.mode === "bench"
                      ? `All enabled Configs are already tagged ${picker.role.id} or pinned.`
                      : "No enabled Configs available to pin."}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setPicker(null);
                      props.onGoToModels();
                    }}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn text-xs cursor-pointer"
                  >
                    <Plus className="w-3.5 h-3.5" /> Create Config in Models
                  </button>
                </div>
              ) : (
                pickerCandidates.map((c) => {
                  const candArtifact = artifacts.find((a) => a.artifact_id === c.artifact_id);
                  const gpuCount = Math.max(1, c.placement.gpus.length);
                  const isWorking =
                    busy === `${picker.role.id}:${c.config_id}` ||
                    busy === `tag:${picker.role.id}:${c.config_id}`;
                  return (
                    <div
                      key={c.config_id}
                      className="px-5 py-3 flex items-center justify-between gap-3 text-xs hover:bg-[var(--ch-surface)] transition-colors"
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex items-center gap-1.5 min-w-0">
                          {c.starred && (
                            <Star
                              className="w-3 h-3 shrink-0"
                              style={{ color: "var(--ch-accent)" }}
                              fill="currentColor"
                            />
                          )}
                          <span className="font-medium truncate">
                            {c.display_name || c.config_id}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 flex-wrap text-[11px] text-[var(--ch-muted)] font-mono tnum">
                          {candArtifact?.quant && <span>{candArtifact.quant} ·</span>}
                          <span className="truncate">{c.engine_component}</span>
                          <span>· {fmtCtx(c.runtime.n_ctx)}</span>
                          <span>
                            · {gpuCount} GPU{gpuCount > 1 ? "s" : ""}
                          </span>
                          {(c.tags ?? []).map((t) => {
                            const matched = findRoleByTag(apiRoles, t);
                            const matchedCol = matched ? resolveRoleColor(matched.color) : null;
                            return (
                              <span
                                key={t}
                                className="px-1.5 py-0.2 rounded-[4px] font-mono text-[10px] border"
                                style={
                                  matchedCol
                                    ? {
                                        borderColor: `color-mix(in srgb, ${matchedCol} 45%, transparent)`,
                                        backgroundColor: `color-mix(in srgb, ${matchedCol} 8%, transparent)`,
                                        color: matchedCol,
                                      }
                                    : {
                                        borderColor: "var(--ch-border)",
                                        color: "var(--ch-muted)",
                                      }
                                }
                              >
                                {t}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                      <button
                        type="button"
                        disabled={isWorking}
                        onClick={async () => {
                          if (picker.mode === "pin") {
                            await doPin(picker.role.id, c.config_id);
                          } else {
                            await doToggleTag(c, picker.role.id, true);
                          }
                          setPicker(null);
                        }}
                        className="px-3 py-1.5 rounded-lg ch-btn-primary shrink-0 font-medium text-xs cursor-pointer"
                      >
                        {isWorking
                          ? "Adding…"
                          : picker.mode === "pin"
                            ? "Pin"
                            : "Add"}
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}

      {/* Create / Edit Role Modal */}
      {roleForm && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setRoleForm(null);
          }}
        >
          <form
            className="w-full max-w-md ch-card rounded-xl p-5 space-y-3 text-xs"
            style={{ backgroundColor: "var(--ch-card)" }}
            onSubmit={(e) => {
              e.preventDefault();
              void submitRoleForm();
            }}
          >
            <h3 className="text-sm font-semibold">
              {roleForm.isNew ? "New API Role" : "Edit API Role"}
            </h3>
            {roleFormError && (
              <p role="alert" className="rounded-lg px-2.5 py-2 ch-pill-err">
                {roleFormError}
              </p>
            )}
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">ID</span>
              <input
                required
                disabled={!roleForm.isNew}
                value={roleForm.role.id}
                onChange={(e) =>
                  updateRoleForm({ id: e.target.value.trim().toLowerCase().replace(/\s+/g, "-") })
                }
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Label</span>
              <input
                required
                value={roleForm.role.label}
                onChange={(e) => updateRoleForm({ label: e.target.value })}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              />
            </label>
            <div className="space-y-1.5">
              <span className="text-[var(--ch-muted)]">Color</span>
              <div className="flex items-center gap-1.5 flex-wrap">
                {ROLE_COLOR_TOKENS.map((swatch) => {
                  const selected = roleForm.role.color.toLowerCase() === swatch.id;
                  return (
                    <button
                      key={swatch.id}
                      type="button"
                      title={swatch.label}
                      aria-label={`Select color ${swatch.label}`}
                      onClick={() => updateRoleForm({ color: swatch.id })}
                      className="w-6 h-6 rounded-full border-2 transition cursor-pointer"
                      style={{
                        backgroundColor: swatch.cssVar,
                        borderColor: selected ? "var(--ch-fg)" : "transparent",
                      }}
                    />
                  );
                })}
                <input
                  type="color"
                  aria-label="Custom role color"
                  value={roleColorToHex(roleForm.role.color)}
                  onChange={(e) => updateRoleForm({ color: e.target.value })}
                  className="w-8 h-6 rounded cursor-pointer bg-transparent"
                  title="Custom hex color"
                />
              </div>
            </div>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Description</span>
              <input
                value={roleForm.role.desc}
                onChange={(e) => updateRoleForm({ desc: e.target.value })}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[var(--ch-muted)]">Initial Config (optional)</span>
              <select
                value={roleForm.role.config_id ?? ""}
                onChange={(e) => updateRoleForm({ config_id: e.target.value || null })}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
              >
                <option value="">Unpinned</option>
                {roleFormEnabled.map((c) => (
                  <option key={c.config_id} value={c.config_id}>
                    {c.display_name || c.config_id}
                  </option>
                ))}
              </select>
            </label>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setRoleForm(null)}
                className="px-3 py-1.5 rounded-lg ch-btn cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Check className="w-3 h-3" /> Save Role
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
