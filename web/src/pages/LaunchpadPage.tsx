import { useMemo, useRef, useState } from "react";
import { Plus } from "lucide-react";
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
import { artifactMatchesMatrixRow, dedupeTags, ROLE_PALETTE } from "../utils/format";
import { ConfigCard } from "../components/ConfigCard";
import { ConfigPickerModal } from "../components/launchpad/ConfigPickerModal";
import { RoleBayModule } from "../components/launchpad/RoleBayModule";
import { RoleEditorModal } from "../components/launchpad/RoleEditorModal";
import { SavedConfigsSection } from "../components/launchpad/SavedConfigsSection";
import {
  DEFAULT_BENCH_FILTER,
  REASONING_RANK,
  BENCH_ORDER_STORAGE,
  SORT_DIR_STORAGE,
  SORT_KEY_STORAGE,
  readSavedBenchOrder,
  readSavedSortDir,
  readSavedSortKey,
} from "../components/launchpad/types";
import type {
  BenchViewFilter,
  DragPayload,
  GpuFilter,
  SortDir,
  SortKey,
  StatusFilter,
} from "../components/launchpad/types";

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
    const cTags = dedupeTags(configs.flatMap((c) => c.tags ?? []))
      .filter((t) => !rTagSet.has(t.toLowerCase()))
      .sort((a, b) => a.localeCompare(b));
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
        Boolean(artifact && artifactMatchesMatrixRow(artifact, r)),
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
            {apiRoles.map((role) => (
              <RoleBayModule
                key={role.id}
                role={role}
                apiRoles={apiRoles}
                configs={configs}
                artifacts={artifacts}
                busy={busy}
                drag={drag}
                roleDropOver={roleDropOver}
                slotDropRoleId={slotDropRoleId}
                benchDropRoleId={benchDropRoleId}
                benchRowDrop={benchRowDrop}
                confirmDelete={confirmDelete}
                openBenchFilterRoleId={openBenchFilterRoleId}
                benchFilter={getBenchFilter(role.id)}
                benchOrderByRole={benchOrder[role.id] ?? []}
                availableFamilies={availableFamilies}
                availableEngines={availableEngines}
                familyByArtifact={familyByArtifact}
                helperFor={helpers}
                renderCard={renderCard}
                roleArticleRefs={roleArticleRefs}
                onDragChange={setDrag}
                onRoleDropOverChange={setRoleDropOver}
                onSlotDropRoleIdChange={setSlotDropRoleId}
                onBenchDropRoleIdChange={setBenchDropRoleId}
                onBenchRowDropChange={setBenchRowDrop}
                onConfirmDeleteChange={setConfirmDelete}
                onOpenBenchFilterRoleIdChange={setOpenBenchFilterRoleId}
                onClearAllDrag={clearAllDrag}
                onDropRole={handleDropRole}
                onDropBenchReorder={handleDropBenchReorder}
                onPin={doPin}
                onUnpin={doUnpin}
                onToggleTag={doToggleTag}
                onPatchBenchFilter={patchBenchFilter}
                onOpenPicker={openPicker}
                onEditRole={openEditRole}
                onDeleteRole={props.onDeleteRole}
                onInspectConfig={props.onInspectConfig}
              />
            ))}
          </div>
        )}
      </section>

      <SavedConfigsSection
        sectionRef={savedConfigsRef}
        filteredAndSortedConfigs={filteredAndSortedConfigs}
        configs={configs}
        tagFilter={tagFilter}
        familyFilter={familyFilter}
        engineFilter={engineFilter}
        gpuFilter={gpuFilter}
        statusFilter={statusFilter}
        search={search}
        sortKey={sortKey}
        sortDir={sortDir}
        hasActiveFilters={hasActiveFilters}
        availableFamilies={availableFamilies}
        availableEngines={availableEngines}
        roleTags={roleTags}
        customTags={customTags}
        apiRoles={apiRoles}
        renderCard={renderCard}
        onUpdateSortKey={updateSortKey}
        onToggleSortDir={toggleSortDir}
        onFamilyFilterChange={setFamilyFilter}
        onEngineFilterChange={setEngineFilter}
        onGpuFilterChange={setGpuFilter}
        onStatusFilterChange={setStatusFilter}
        onSearchChange={setSearch}
        onTagFilterChange={setTagFilter}
        onResetFilters={resetFilters}
      />

      {picker && (
        <ConfigPickerModal
          picker={picker}
          pickerCandidates={pickerCandidates}
          pickerSearch={pickerSearch}
          busy={busy}
          artifacts={artifacts}
          apiRoles={apiRoles}
          onPickerSearchChange={setPickerSearch}
          onClose={() => setPicker(null)}
          onCreateConfig={props.onGoToModels}
          doPin={doPin}
          doToggleTag={doToggleTag}
        />
      )}

      {roleForm && (
        <RoleEditorModal
          roleForm={roleForm}
          roleFormError={roleFormError}
          roleFormEnabled={roleFormEnabled}
          onUpdateRoleForm={updateRoleForm}
          onClose={() => setRoleForm(null)}
          onSubmit={submitRoleForm}
        />
      )}
    </div>
  );
}
