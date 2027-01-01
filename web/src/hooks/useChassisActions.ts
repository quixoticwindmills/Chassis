import { useCallback } from "react";
import { api } from "../api/client";
import type { ChassisData } from "./useChassisData";
import { VALID_THEMES } from "./useChassisData";
import {
  compatibleEnginesForFormat,
  defaultKvQuantForEngine,
  hfExtensionsFromEngines,
} from "../utils/format";
import type {
  ApiRole,
  ChassisRecipe,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RunConfig,
  SettingsConfig,
  ThemeId,
} from "../types/chassis";

export interface ChassisActions {
  handleSaveSettings: (next: SettingsConfig) => Promise<void>;
  handleThemeChange: (nextTheme: ThemeId) => void;
  handleSaveConfig: (updated: RunConfig) => Promise<void>;
  handleToggleStar: (config: RunConfig) => Promise<void>;
  handleDuplicateConfig: (config: RunConfig) => Promise<void>;
  handleDeleteConfig: (configId: string) => Promise<void>;
  handleCreateConfigForVariant: (family: ModelFamily, variant: ModelArtifact) => Promise<void>;
  handleApplyRecipeAsConfig: (
    recipe: ChassisRecipe,
    variant: ModelArtifact,
    family?: ModelFamily,
  ) => Promise<void>;
  handleRenameConfig: (config: RunConfig, nextDisplayName: string | null) => Promise<void>;
  handleToggleConfigTag: (config: RunConfig, tag: string, add: boolean) => Promise<void>;
  handlePinToRole: (roleId: string, configId: string) => Promise<void>;
  handleUnpinRole: (roleId: string) => Promise<void>;
  handleCreateRole: (role: ApiRole) => Promise<void>;
  handleUpdateRole: (role: ApiRole) => Promise<void>;
  handleDeleteRole: (roleId: string) => Promise<void>;
  handleReorderRoles: (nextRoles: ApiRole[]) => Promise<void>;
  handleToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => Promise<void>;
  handleToggleLaunchRole: (
    role: ApiRole,
    bound: RunConfig,
    currentlyLoaded: boolean,
  ) => Promise<void>;
  handleRescanHardware: () => Promise<void>;
  handleActivatePowerProfile: (profileId: string) => Promise<void>;
  handleSubmitQueuedDownloads: () => Promise<void>;
  handleApplyRouterConfig: (force: boolean) => Promise<void>;
  handlePauseAll: () => Promise<void>;
  handleResumeAll: () => Promise<void>;
  handleResumeRouter: () => Promise<void>;
  handleStopConfig: (configId: string) => Promise<void>;
}

export interface UseChassisActionsOptions {
  data: ChassisData;
  showToast: (msg: string) => void;
  onInspectConfig: (configId: string | null) => void;
}

export function useChassisActions({
  data,
  showToast,
  onInspectConfig,
}: UseChassisActionsOptions): ChassisActions {
  const {
    hardware,
    setHardware,
    settings,
    setSettings,
    setConfigs,
    roles,
    setRoles,
    engines,
    setRouterStatus,
    setSystemStatus,
    setTheme,
    loadAll,
    refreshRouterStatus,
    launchingConfigsRef,
    setLaunchingConfigIds,
  } = data;

  const handleSaveSettings = useCallback(
    async (next: SettingsConfig) => {
      const powerChanged = next.power_enabled !== settings.power_enabled;
      const saved = await api.saveSettings(next);
      setSettings(saved);
      if (VALID_THEMES.includes(saved.ui_theme as ThemeId)) {
        setTheme(saved.ui_theme as ThemeId);
      }
      if (powerChanged) {
        const fresh = await api.getSystemStatus().catch(() => null);
        if (fresh) setSystemStatus(fresh);
      }
    },
    [settings, setSettings, setSystemStatus, setTheme],
  );

  const handleThemeChange = useCallback(
    (nextTheme: ThemeId) => {
      setTheme(nextTheme);
      const updated = { ...settings, ui_theme: nextTheme };
      setSettings(updated);
      api.saveSettings(updated).catch(() => {});
    },
    [settings, setSettings, setTheme],
  );

  const handleSaveConfig = useCallback(
    async (updated: RunConfig) => {
      const saved = await api.updateConfig(updated.config_id, updated);
      setConfigs((prev) => prev.map((s) => (s.config_id === saved.config_id ? saved : s)));
      if (!saved.enabled || saved.status === "disabled") {
        try {
          const fresh = await api.getRoles();
          setRoles(fresh);
        } catch {
          setRoles((prev) =>
            prev
              ? {
                  ...prev,
                  roles: prev.roles.map((r) =>
                    r.config_id === saved.config_id ? { ...r, config_id: null } : r,
                  ),
                }
              : prev,
          );
        }
      }
      const rs = await api.getRouterStatus().catch(() => null);
      if (rs) setRouterStatus(rs);
    },
    [setConfigs, setRoles, setRouterStatus],
  );

  const handleToggleStar = useCallback(
    async (config: RunConfig) => {
      const updated = { ...config, starred: !config.starred };
      setConfigs((prev) => prev.map((s) => (s.config_id === config.config_id ? updated : s)));
      try {
        await api.updateConfig(config.config_id, updated);
      } catch {
        await loadAll();
      }
    },
    [loadAll, setConfigs],
  );

  const handleDuplicateConfig = useCallback(
    async (config: RunConfig) => {
      const suffix = Math.floor(Math.random() * 90 + 10);
      const copy: RunConfig = {
        ...structuredClone(config),
        config_id: `${config.config_id}-copy-${suffix}`,
        display_name: `${config.display_name || config.config_id} (Copy)`,
        starred: false,
        status: "uncalibrated",
      };
      try {
        const created = await api.createConfig(copy);
        setConfigs((prev) => [...prev, created]);
        void refreshRouterStatus();
        onInspectConfig(created.config_id);
        showToast(`Duplicated ${config.display_name || config.config_id}`);
      } catch (err) {
        showToast(`Duplicate failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [onInspectConfig, refreshRouterStatus, setConfigs, showToast],
  );

  const handleDeleteConfig = useCallback(
    async (configId: string) => {
      try {
        const res = await api.deleteConfig(configId);
        setConfigs((prev) => prev.filter((s) => s.config_id !== configId));
        if (res.unpinned_roles?.length) {
          setRoles((prev) =>
            prev
              ? {
                  ...prev,
                  roles: prev.roles.map((r) =>
                    res.unpinned_roles.includes(r.id) ? { ...r, config_id: null } : r,
                  ),
                }
              : prev,
          );
        }
        void refreshRouterStatus();
        onInspectConfig(null);
        showToast(
          res.unpinned_roles?.length
            ? `Deleted ${configId} (unpinned: ${res.unpinned_roles.join(", ")})`
            : `Deleted ${configId}`,
        );
      } catch (err) {
        showToast(`Delete failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [onInspectConfig, refreshRouterStatus, setConfigs, setRoles, showToast],
  );

  const handleCreateConfigForVariant = useCallback(
    async (family: ModelFamily, variant: ModelArtifact) => {
      const hwCompatIds = compatibleEnginesForFormat(variant.format, engines, {
        requireHardwareMatch: true,
      });
      const compatEngineIds =
        hwCompatIds.length > 0 ? hwCompatIds : compatibleEnginesForFormat(variant.format, engines);
      const chosenEngineId = compatEngineIds[0] ?? engines[0]?.id ?? "llama.cpp:baseline";
      const chosenEngine = engines.find((e) => e.id === chosenEngineId);
      const defaultKv = defaultKvQuantForEngine(chosenEngine);
      const gpu0 = hardware?.gpus[0];
      const slug = `${family.family_id}-${variant.quant || variant.format}`
        .toLowerCase()
        .replace(/[^a-z0-9._-]+/g, "-")
        .slice(0, 64);
      const suffix = Math.floor(Math.random() * 90 + 10);
      const newConfig: RunConfig = {
        schema_version: 2,
        config_id: `${slug}-${suffix}`,
        display_name: `${family.name} · ${variant.quant || variant.format.toUpperCase()}`,
        enabled: true,
        starred: false,
        expose_in_api: false,
        tags: [],
        power_profile: null,
        power_limits_w: {},
        reasoning_mode: "off",
        sampler: {
          temperature: 0.6,
          top_p: 0.95,
          top_k: null,
          min_p: null,
          repeat_penalty: null,
          presence_penalty: null,
          frequency_penalty: null,
          seed: null,
        },
        status: "uncalibrated",
        artifact_id: variant.artifact_id,
        engine_component: chosenEngineId,
        protocols: ["openai"],
        sandbox_profile: settings.sandbox_default,
        scheduling: { evict_cost: 10, ttl_seconds: 900, preload: false },
        placement: {
          gpus: gpu0
            ? [{ pool: gpu0.pool, pci_bus_id: gpu0.pci_bus_id, gpu_uuid: gpu0.gpu_uuid }]
            : [],
          offload_strategy: "vram_only",
          calibration_margin_pct: 12,
          observed_peak_mib: {},
          calibrated_capacities_mib: {},
        },
        runtime: {
          n_ctx: 32768,
          parallel: 1,
          kv_quant: { k: defaultKv, v: defaultKv },
          chat_template_id: family.default_template_id,
          enable_vision: true,
          mmproj_path: null,
          quality_shortcuts: [],
          strip_params: [],
          loaded_loras: [],
          extra_args: [],
          engine_config_overrides: {},
          extra_env: {},
        },
        drift_reasons: [],
        tight_headroom_warning: false,
      };

      try {
        const created = await api.createConfig(newConfig);
        setConfigs((prev) => [...prev, created]);
        void refreshRouterStatus();
        onInspectConfig(created.config_id);
        showToast(`Created Config ${created.display_name}`);
      } catch (err) {
        showToast(`Create failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [engines, hardware, onInspectConfig, refreshRouterStatus, setConfigs, settings, showToast],
  );

  const handleApplyRecipeAsConfig = useCallback(
    async (recipe: ChassisRecipe, variant: ModelArtifact, family?: ModelFamily) => {
      const gpu0 = hardware?.gpus[0];
      const baseName = (family?.name ?? variant.name)
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "");
      const suffix = Math.random().toString(36).slice(2, 6);
      const configId = `${baseName || "model"}-recipe-${suffix}`;
      const offloadRaw = recipe.offload_strategy;
      const offload: RunConfig["placement"]["offload_strategy"] =
        offloadRaw === "moe_ram_offload" || offloadRaw === "tiered_ssd_offload"
          ? offloadRaw
          : "vram_only";
      const newConfig: RunConfig = {
        schema_version: 2,
        config_id: configId,
        display_name: `${family?.name ?? variant.name} (${recipe.n_ctx >= 1024 ? `${Math.round(recipe.n_ctx / 1024)}K` : recipe.n_ctx} recipe)`,
        enabled: true,
        starred: false,
        expose_in_api: false,
        tags: [],
        power_profile: null,
        power_limits_w: {},
        reasoning_mode: "medium",
        sampler: {
          temperature: null,
          top_p: null,
          top_k: null,
          min_p: null,
          repeat_penalty: null,
          presence_penalty: null,
          frequency_penalty: null,
          seed: null,
        },
        status: "uncalibrated",
        artifact_id: variant.artifact_id,
        engine_component: recipe.engine_component || "llama.cpp:baseline",
        protocols: ["openai"],
        sandbox_profile: settings.sandbox_default,
        scheduling: { evict_cost: 50, ttl_seconds: 600, preload: false },
        placement: {
          gpus: gpu0
            ? [{ pool: gpu0.pool, pci_bus_id: gpu0.pci_bus_id, gpu_uuid: gpu0.gpu_uuid }]
            : [],
          offload_strategy: offload,
          calibration_margin_pct: 5,
          observed_peak_mib: {},
          calibrated_capacities_mib: {},
        },
        runtime: {
          n_ctx: recipe.n_ctx || 8192,
          parallel: recipe.parallel || 1,
          kv_quant: {
            k: recipe.kv_quant?.k || "q8_0",
            v: recipe.kv_quant?.v || "q8_0",
          },
          chat_template_id: family?.default_template_id ?? null,
          enable_vision: true,
          mmproj_path: null,
          quality_shortcuts: recipe.quality_shortcuts ?? [],
          strip_params: [],
          loaded_loras: [],
          extra_args: recipe.extra_args ?? [],
          engine_config_overrides: {},
          extra_env: {},
        },
        drift_reasons: [],
        tight_headroom_warning: false,
      };
      const created = await api.createConfig(newConfig);
      setConfigs((prev) => [...prev, created]);
      void refreshRouterStatus();
      onInspectConfig(created.config_id);
      showToast(`Applied benchmark recipe as Config ${created.config_id}`);
    },
    [hardware, onInspectConfig, refreshRouterStatus, setConfigs, settings, showToast],
  );

  const applyAutoRoleTagLocally = useCallback(
    (roleId: string, configId: string | null) => {
      if (!configId) return;
      setConfigs((prev) =>
        prev.map((c) =>
          c.config_id === configId && !(c.tags ?? []).includes(roleId)
            ? { ...c, tags: [...(c.tags ?? []), roleId] }
            : c,
        ),
      );
    },
    [setConfigs],
  );

  const handleRenameConfig = useCallback(
    async (config: RunConfig, nextDisplayName: string | null) => {
      const updated: RunConfig = { ...config, display_name: nextDisplayName };
      try {
        await handleSaveConfig(updated);
        showToast(`Renamed to ${nextDisplayName || config.config_id}`);
      } catch (err) {
        showToast(`Rename failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [handleSaveConfig, showToast],
  );

  const handleToggleConfigTag = useCallback(
    async (config: RunConfig, tag: string, add: boolean) => {
      const existing = config.tags ?? [];
      const hasTag = existing.some((t) => t.toLowerCase() === tag.toLowerCase());
      if (add && hasTag) return;
      if (!add && !hasTag) return;
      const nextTags = add
        ? [...existing, tag]
        : existing.filter((t) => t.toLowerCase() !== tag.toLowerCase());
      const updated: RunConfig = { ...config, tags: nextTags };
      try {
        await handleSaveConfig(updated);
        showToast(
          add
            ? `Added ${config.display_name || config.config_id} to ${tag}`
            : `Removed ${tag} from ${config.display_name || config.config_id}`,
        );
      } catch (err) {
        showToast(`Tag update failed: ${err instanceof Error ? err.message : String(err)}`);
        throw err;
      }
    },
    [handleSaveConfig, showToast],
  );

  const handlePinToRole = useCallback(
    async (roleId: string, configId: string) => {
      const role = roles?.roles.find((r) => r.id === roleId);
      if (!role) return;
      const saved = await api.updateRole(roleId, { ...role, config_id: configId });
      setRoles((prev) =>
        prev ? { ...prev, roles: prev.roles.map((r) => (r.id === saved.id ? saved : r)) } : prev,
      );
      applyAutoRoleTagLocally(saved.id, saved.config_id);
      await refreshRouterStatus();
      showToast(`Pinned ${configId} as ${roleId}`);
    },
    [applyAutoRoleTagLocally, refreshRouterStatus, roles, setRoles, showToast],
  );

  const handleUnpinRole = useCallback(
    async (roleId: string) => {
      const role = roles?.roles.find((r) => r.id === roleId);
      if (!role) return;
      const saved = await api.updateRole(roleId, { ...role, config_id: null });
      setRoles((prev) =>
        prev ? { ...prev, roles: prev.roles.map((r) => (r.id === saved.id ? saved : r)) } : prev,
      );
      await refreshRouterStatus();
      showToast(`Unpinned ${roleId}`);
    },
    [refreshRouterStatus, roles, setRoles, showToast],
  );

  const handleCreateRole = useCallback(
    async (role: ApiRole) => {
      try {
        const saved = await api.createRole(role);
        setRoles((prev) =>
          prev ? { ...prev, roles: [...prev.roles, saved] } : { schema_version: 2, roles: [saved] },
        );
        applyAutoRoleTagLocally(saved.id, saved.config_id);
        void refreshRouterStatus();
        showToast(`Created API Role ${saved.id}`);
      } catch (err) {
        showToast(`Create role failed: ${err instanceof Error ? err.message : String(err)}`);
        throw err;
      }
    },
    [applyAutoRoleTagLocally, refreshRouterStatus, setRoles, showToast],
  );

  const handleUpdateRole = useCallback(
    async (role: ApiRole) => {
      try {
        const saved = await api.updateRole(role.id, role);
        setRoles((prev) =>
          prev ? { ...prev, roles: prev.roles.map((r) => (r.id === saved.id ? saved : r)) } : prev,
        );
        applyAutoRoleTagLocally(saved.id, saved.config_id);
        void refreshRouterStatus();
        showToast(`Updated API Role ${saved.id}`);
      } catch (err) {
        showToast(`Update role failed: ${err instanceof Error ? err.message : String(err)}`);
        throw err;
      }
    },
    [applyAutoRoleTagLocally, refreshRouterStatus, setRoles, showToast],
  );

  const handleDeleteRole = useCallback(
    async (roleId: string) => {
      try {
        await api.deleteRole(roleId);
        setRoles((prev) =>
          prev ? { ...prev, roles: prev.roles.filter((r) => r.id !== roleId) } : prev,
        );
        void refreshRouterStatus();
        showToast(`Deleted API Role ${roleId}`);
      } catch (err) {
        showToast(`Delete role failed: ${err instanceof Error ? err.message : String(err)}`);
        throw err;
      }
    },
    [refreshRouterStatus, setRoles, showToast],
  );

  const handleReorderRoles = useCallback(
    async (nextRoles: ApiRole[]) => {
      const prevRoles = roles;
      const nextPayload: RolesConfig = {
        schema_version: roles?.schema_version ?? 2,
        roles: nextRoles,
      };
      setRoles(nextPayload);
      try {
        const saved = await api.updateRoles(nextPayload);
        setRoles(saved);
        void refreshRouterStatus();
      } catch (err) {
        setRoles(prevRoles);
        showToast(`Reorder failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [refreshRouterStatus, roles, setRoles, showToast],
  );

  const handleToggleLaunch = useCallback(
    async (config: RunConfig, currentlyLoaded: boolean) => {
      const label = config.display_name || config.config_id;
      try {
        if (currentlyLoaded) {
          await api.pauseRouter(config.config_id);
        showToast(`Paused ${label}`);
        } else {
          if (launchingConfigsRef.current.has(config.config_id)) {
          showToast(`Already loading ${label}...`);
            return;
          }
          launchingConfigsRef.current.add(config.config_id);
          setLaunchingConfigIds((prev) =>
            prev.includes(config.config_id) ? prev : [...prev, config.config_id],
          );
          try {
          showToast(`Loading ${label}...`);
            await api.applyRouterConfig(false);
            await api.resumeRouter(config.config_id).catch(() => {});
            await api.warmConfig(config.config_id);
          showToast(`Ready to serve ${label} on :${settings.router_port}`);
          } finally {
            launchingConfigsRef.current.delete(config.config_id);
            setLaunchingConfigIds((prev) => prev.filter((id) => id !== config.config_id));
          }
        }
        await refreshRouterStatus();
      } catch (err) {
        showToast(`Router action failed: ${err instanceof Error ? err.message : String(err)}`);
        await refreshRouterStatus();
      }
    },
    [launchingConfigsRef, refreshRouterStatus, setLaunchingConfigIds, settings, showToast],
  );

  const handleToggleLaunchRole = useCallback(
    async (role: ApiRole, bound: RunConfig, currentlyLoaded: boolean) => {
      const label = role.label || role.id;
      try {
        if (currentlyLoaded) {
          await api.pauseRouter(bound.config_id);
        showToast(`Paused ${label}`);
        } else {
          if (launchingConfigsRef.current.has(bound.config_id)) {
          showToast(`Already loading ${label}...`);
            return;
          }
          launchingConfigsRef.current.add(bound.config_id);
          setLaunchingConfigIds((prev) =>
            prev.includes(bound.config_id) ? prev : [...prev, bound.config_id],
          );
          try {
          showToast(`Loading ${label}...`);
            await api.applyRouterConfig(false);
            await api.resumeRouter(bound.config_id).catch(() => {});
            await api.warmRole(role.id);
          showToast(`Ready to serve ${label} on :${settings.router_port}`);
          } finally {
            launchingConfigsRef.current.delete(bound.config_id);
            setLaunchingConfigIds((prev) => prev.filter((id) => id !== bound.config_id));
          }
        }
        await refreshRouterStatus();
      } catch (err) {
        showToast(`Router action failed: ${err instanceof Error ? err.message : String(err)}`);
        await refreshRouterStatus();
      }
    },
    [launchingConfigsRef, refreshRouterStatus, setLaunchingConfigIds, settings, showToast],
  );

  const handleRescanHardware = useCallback(async () => {
    try {
      const res = await api.rescanHardware();
      setHardware(res.hardware);
      await loadAll();
      const affectedCount = Array.isArray(res.affected_configs)
        ? res.affected_configs.length
        : Object.keys(res.affected_configs ?? {}).length;
      showToast(
        res.drifted
          ? `Hardware drift detected (${affectedCount} config(s) flagged)`
          : "Hardware rescanned — no drift",
      );
    } catch (err) {
      showToast(`Rescan failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [loadAll, setHardware, showToast]);

  const handleActivatePowerProfile = useCallback(
    async (profileId: string) => {
      try {
        await api.activatePowerProfile(profileId);
        setSettings((prev) => ({ ...prev, active_power_profile: profileId }));
        showToast(`Activated power profile: ${profileId}`);
      } catch (err) {
        showToast(`Power switch failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [setSettings, showToast],
  );

  const handleSubmitQueuedDownloads = useCallback(async () => {
    const queued = [...(settings.pending_downloads ?? [])];
    let submitted = 0;
    const failedItems: typeof queued = [];
    for (const item of queued) {
      try {
        let fname = item.filename ?? "";
        if (!fname) {
          const [owner, repo] = item.repo_id.split("/", 2);
          if (owner && repo) {
            const filesRes = await api.getHfFiles(owner, repo);
            const allowedExts = hfExtensionsFromEngines(engines);
            const match = filesRes.files.find((f) =>
              allowedExts.some((ext) => f.path.toLowerCase().endsWith(ext)),
            );
            fname = match?.path ?? filesRes.files[0]?.path ?? "";
          }
        }
        if (fname) {
          await api.downloadHf(item.repo_id, fname);
          submitted += 1;
        } else {
          failedItems.push(item);
        }
      } catch (err) {
        failedItems.push(item);
        showToast(
          `Download failed for ${item.repo_id}: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
    if (submitted > 0) {
      showToast(`Queued ${submitted} download job(s). Track progress on Models page.`);
      const cleared = { ...settings, pending_downloads: failedItems };
      setSettings(cleared);
      await api.saveSettings(cleared).catch(() => {});
    }
  }, [engines, settings, setSettings, showToast]);

  const handleApplyRouterConfig = useCallback(
    async (force: boolean) => {
      try {
        const res = await api.applyRouterConfig(force);
        await loadAll();
        showToast(`Router config ${res.status}`);
      } catch (err) {
        showToast(`Apply failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [loadAll, showToast],
  );

  const handlePauseAll = useCallback(async () => {
    try {
      await api.pauseRouter();
      showToast("Router paused");
    } catch (err) {
      showToast(`Pause failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    await refreshRouterStatus();
  }, [refreshRouterStatus, showToast]);

  const handleResumeAll = useCallback(async () => {
    try {
      await api.resumeRouter();
      showToast("Router resumed");
    } catch (err) {
      showToast(`Resume failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    await refreshRouterStatus();
  }, [refreshRouterStatus, showToast]);

  const handleResumeRouter = handleResumeAll;

  const handleStopConfig = useCallback(
    async (configId: string) => {
      try {
        await api.pauseRouter(configId);
        showToast(`Paused ${configId}`);
      } catch (err) {
        showToast(`Pause failed: ${err instanceof Error ? err.message : String(err)}`);
      }
      await refreshRouterStatus();
    },
    [refreshRouterStatus, showToast],
  );

  return {
    handleSaveSettings,
    handleThemeChange,
    handleSaveConfig,
    handleToggleStar,
    handleDuplicateConfig,
    handleDeleteConfig,
    handleCreateConfigForVariant,
    handleApplyRecipeAsConfig,
    handleRenameConfig,
    handleToggleConfigTag,
    handlePinToRole,
    handleUnpinRole,
    handleCreateRole,
    handleUpdateRole,
    handleDeleteRole,
    handleReorderRoles,
    handleToggleLaunch,
    handleToggleLaunchRole,
    handleRescanHardware,
    handleActivatePowerProfile,
    handleSubmitQueuedDownloads,
    handleApplyRouterConfig,
    handlePauseAll,
    handleResumeAll,
    handleResumeRouter,
    handleStopConfig,
  };
}
