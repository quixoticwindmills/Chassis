import { useCallback, useEffect, useState } from "react";
import { api, onAuthRequired } from "./api/client";
import { useTelemetryStream } from "./api/useTelemetryStream";
import { CommandPalette } from "./components/CommandPalette";
import { Header } from "./components/Header";
import { QuickConnectModal } from "./components/QuickConnectModal";
import { ServingDrawer } from "./components/ServingDrawer";
import { Sidebar } from "./components/Sidebar";
import { ConfigInspector } from "./components/ConfigInspector";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { EnginesPage } from "./pages/EnginesPage";
import { LaunchpadPage } from "./pages/LaunchpadPage";
import { ModelsPage } from "./pages/ModelsPage";
import { NetworkPage } from "./pages/NetworkPage";
import { PluginHostPage } from "./pages/PluginHostPage";
import { RigPage } from "./pages/RigPage";
import { SettingsPage } from "./pages/SettingsPage";
import { useChassisActions } from "./hooks/useChassisActions";
import { useChassisData } from "./hooks/useChassisData";
import type { CoreTab } from "./types/chassis";

export function App() {
  const [authRevision, setAuthRevision] = useState(0);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authTokenInput, setAuthTokenInput] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const stream = useTelemetryStream(authRevision);

  const data = useChassisData(stream);
  const {
    hardware,
    settings,
    systemStatus,
    configs,
    roles,
    artifacts,
    families,
    templates,
    loras,
    updates,
    engines,
    matrixRows,
    communityRows,
    setCommunityRows,
    egressEvents,
    plugins,
    theme,
    loadAll,
    mergedRouterStatus,
    runningCount,
  } = data;

  const [activeTab, setActiveTab] = useState<CoreTab>("launchpad");

  // Drill-down & filter state
  const [selectedFamilyId, setSelectedFamilyId] = useState<string | null>(null);
  const [selectedVariantId, setSelectedVariantId] = useState<string | null>(null);
  const [modelsEngineFilter, setModelsEngineFilter] = useState<string>("all");
  const [selectedEngineId, setSelectedEngineId] = useState<string | null>(null);
  const [benchEngineFilter, setBenchEngineFilter] = useState<string>("all");
  const [benchFamilyFilter, setBenchFamilyFilter] = useState<string>("all");

  // Drawers & modals
  const [inspectorConfigId, setInspectorConfigId] = useState<string | null>(null);
  const [navCollapsed, setNavCollapsed] = useState(false);
  const [servingOpen, setServingOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1100 : true,
  );
  const [connectOpen, setConnectOpen] = useState(false);
  const [cmdkOpen, setCmdkOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = window.setTimeout(() => setToastMsg(null), 2800);
    return () => window.clearTimeout(t);
  }, [toastMsg]);

  useEffect(() => {
    return onAuthRequired(() => {
      setAuthModalOpen(true);
    });
  }, []);

  const handleSubmitAdminToken = async () => {
    const trimmed = authTokenInput.trim();
    if (!trimmed || authSubmitting) return;
    setAuthSubmitting(true);
    setAuthError(null);
    try {
      await api.createAuthSession(trimmed);
      setAuthTokenInput("");
      setAuthModalOpen(false);
      setAuthRevision((r) => r + 1);
      await loadAll();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleSignedOut = useCallback(() => {
    setAuthRevision((r) => r + 1);
    void loadAll();
  }, [loadAll]);

  // Global keyboard shortcuts (Cmd/Ctrl+K, Escape)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdkOpen((o) => !o);
      } else if (e.key === "Escape") {
        setCmdkOpen(false);
        setInspectorConfigId(null);
        setConnectOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const actions = useChassisActions({
    data,
    showToast,
    onInspectConfig: setInspectorConfigId,
  });

  const inspectedConfig = configs.find((s) => s.config_id === inspectorConfigId) ?? null;
  const inspectedArtifact = inspectedConfig
    ? artifacts.find((a) => a.artifact_id === inspectedConfig.artifact_id)
    : undefined;
  const inspectedFamily = inspectedConfig
    ? families.find((f) => f.variants.some((v) => v.artifact_id === inspectedConfig.artifact_id))
    : undefined;
  const inspectedLoaded = inspectedConfig
    ? ["ready", "running", "starting"].includes(
        mergedRouterStatus?.live.model_states[inspectedConfig.config_id] ?? "",
      )
    : false;

  const activePlugin = activeTab.startsWith("plugin:")
    ? plugins.find((p) => p.id === activeTab.slice("plugin:".length)) ?? null
    : null;

  return (
    <div className="h-screen overflow-hidden flex flex-col text-sm">
      <Header
        hardware={hardware}
        liveGpus={stream.gpus}
        liveHost={stream.host}
        telemetryHistory={stream.history}
        settings={settings}
        routerStatus={mergedRouterStatus}
        runningCount={runningCount}
        pendingStaged={Boolean(mergedRouterStatus?.pending_staged)}
        navCollapsed={navCollapsed}
        rightOpen={servingOpen}
        onOpenCommandPalette={() => setCmdkOpen(true)}
        onRefresh={() => {
          void loadAll();
          showToast("Refreshed state");
        }}
        onToggleServing={() => setServingOpen((o) => !o)}
        onResumeRouter={actions.handleResumeRouter}
        onNavigate={(tab) => setActiveTab(tab)}
      />

      <div className="flex-1 flex flex-col md:flex-row min-h-0 min-w-0">
        <Sidebar
          activeTab={activeTab}
          plugins={plugins}
          theme={theme}
          runningCount={runningCount}
          collapsed={navCollapsed}
          onToggleCollapse={() => setNavCollapsed((c) => !c)}
          onSelectTab={(tab) => {
            setActiveTab(tab);
            if (tab === "models") {
              setSelectedFamilyId(null);
              setSelectedVariantId(null);
            } else if (tab === "engines") {
              setSelectedEngineId(null);
            }
          }}
          onChangeTheme={actions.handleThemeChange}
        />

        <main className="flex-1 min-w-0 overflow-y-auto px-4 sm:px-6 py-5">
          <div className="max-w-7xl mx-auto">
          {(settings.pending_downloads ?? []).length > 0 && (
            <div className="mb-4 ch-card rounded-xl p-3.5 text-xs flex flex-wrap items-center justify-between gap-3 border ch-divider">
              <div className="space-y-0.5">
                <div className="font-semibold">Queued Model Downloads from Setup</div>
                <div className="text-[var(--ch-muted)]">
                  {(settings.pending_downloads ?? [])
                    .map((d) => d.label || d.repo_id)
                    .join(" · ")}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void actions.handleSubmitQueuedDownloads()}
                  className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
                >
                  Download Now
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    const next = { ...settings, pending_downloads: [] };
                    await actions.handleSaveSettings(next);
                  }}
                  className="px-2.5 py-1.5 rounded-lg ch-btn"
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}
          {activeTab === "launchpad" && (
            <LaunchpadPage
              configs={configs}
              artifacts={artifacts}
              families={families}
              engines={engines}
              hardware={hardware}
              settings={settings}
              roles={roles}
              routerStatus={mergedRouterStatus}
              matrixRows={matrixRows}
              onCreateRole={actions.handleCreateRole}
              onUpdateRole={actions.handleUpdateRole}
              onDeleteRole={actions.handleDeleteRole}
              onReorderRoles={actions.handleReorderRoles}
              onInspectConfig={(id) => {
                setInspectorConfigId(id);
              }}
              onToggleStar={actions.handleToggleStar}
              onRenameConfig={actions.handleRenameConfig}
              onDuplicateConfig={actions.handleDuplicateConfig}
              onToggleLaunch={actions.handleToggleLaunch}
              onToggleLaunchRole={actions.handleToggleLaunchRole}
              onPinToRole={actions.handlePinToRole}
              onUnpinRole={actions.handleUnpinRole}
              onToggleConfigTag={actions.handleToggleConfigTag}
              onToast={showToast}
              onGoToModels={() => {
                setSelectedFamilyId(null);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
            />
          )}

          {activeTab === "models" && (
            <ModelsPage
              families={families}
              configs={configs}
              engines={engines}
              templates={templates}
              loras={loras}
              matrixRows={matrixRows}
              hardware={hardware}
              settings={settings}
              roles={roles}
              routerStatus={mergedRouterStatus}
              wsDownloads={stream.downloads}
              selectedFamilyId={selectedFamilyId}
              selectedVariantId={selectedVariantId}
              engineFilter={modelsEngineFilter}
              onSelectFamily={setSelectedFamilyId}
              onSelectVariant={setSelectedVariantId}
              onClearEngineFilter={() => setModelsEngineFilter("all")}
              onRefreshAll={loadAll}
              onCreateConfigForVariant={actions.handleCreateConfigForVariant}
              onInspectConfig={(id) => {
                setInspectorConfigId(id);
              }}
              onToggleStar={actions.handleToggleStar}
              onRenameConfig={actions.handleRenameConfig}
              onDuplicateConfig={actions.handleDuplicateConfig}
              onToggleLaunch={actions.handleToggleLaunch}
              onOpenBenchmarksForFamily={(familyId) => {
                setBenchFamilyFilter(familyId);
                setBenchEngineFilter("all");
                setActiveTab("benchmarks");
              }}
              onToast={showToast}
            />
          )}

          {activeTab === "engines" && (
            <EnginesPage
              updates={updates}
              engines={engines}
              families={families}
              configs={configs}
              matrixRows={matrixRows}
              selectedEngineId={selectedEngineId}
              onSelectEngine={setSelectedEngineId}
              onOpenModelsForEngine={(component) => {
                setModelsEngineFilter(component);
                setSelectedFamilyId(null);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
              onOpenBenchmarksForEngine={(component) => {
                setBenchEngineFilter(component);
                setBenchFamilyFilter("all");
                setActiveTab("benchmarks");
              }}
              onOpenVariant={(famId, artId) => {
                setSelectedFamilyId(famId);
                setSelectedVariantId(artId);
                setActiveTab("models");
              }}
              onInspectConfig={(id) => {
                setInspectorConfigId(id);
              }}
              onRefreshAll={loadAll}
              onToast={showToast}
            />
          )}

          {activeTab === "benchmarks" && (
            <BenchmarksPage
              rows={matrixRows}
              communityRows={communityRows}
              families={families}
              configs={configs}
              settings={settings}
              engineFilter={benchEngineFilter}
              familyFilter={benchFamilyFilter}
              onEngineFilterChange={setBenchEngineFilter}
              onFamilyFilterChange={setBenchFamilyFilter}
              onImportCommunityRows={(imported) => setCommunityRows((prev) => [...prev, ...imported])}
              onOpenFamily={(famId) => {
                setSelectedFamilyId(famId);
                setSelectedVariantId(null);
                setActiveTab("models");
              }}
              onApplyRecipeAsConfig={actions.handleApplyRecipeAsConfig}
              onRefreshAll={loadAll}
              onToast={showToast}
            />
          )}

          {activeTab === "rig" && (
            <RigPage
              hardware={hardware}
              liveGpus={stream.gpus}
              liveHost={stream.host}
              telemetryHistory={stream.history}
              settings={settings}
              systemStatus={systemStatus}
              onRescanHardware={actions.handleRescanHardware}
              onActivatePowerProfile={actions.handleActivatePowerProfile}
              onGoToSettings={() => setActiveTab("settings")}
            />
          )}

          {activeTab === "network" && (
            <NetworkPage
              settings={settings}
              onSaveSettings={actions.handleSaveSettings}
              onSignedOut={handleSignedOut}
              onToast={showToast}
            />
          )}

          {activeTab === "settings" && (
            <SettingsPage
              settings={settings}
              hardware={hardware}
              systemStatus={systemStatus}
              egressEvents={egressEvents}
              onSaveSettings={actions.handleSaveSettings}
              onThemeChange={actions.handleThemeChange}
              onRescanHardware={actions.handleRescanHardware}
              onOpenNetwork={() => setActiveTab("network")}
              onToast={showToast}
            />
          )}

          {activePlugin && <PluginHostPage plugin={activePlugin} />}
          </div>
        </main>

        {/* Persistent Right Model Serving Panel (Apollo-style) */}
        <ServingDrawer
          open={servingOpen}
          routerStatus={mergedRouterStatus}
          roles={roles}
          configs={configs}
          settings={settings}
          systemStatus={systemStatus}
          onClose={() => setServingOpen(false)}
          onActivatePowerProfile={actions.handleActivatePowerProfile}
          onLoadConfig={(config) => actions.handleToggleLaunch(config, false)}
          onInspectConfig={(configId) => {
            setInspectorConfigId(configId);
          }}
          onOpenConnect={() => setConnectOpen(true)}
          onApplyConfig={actions.handleApplyRouterConfig}
          onPauseAll={actions.handlePauseAll}
          onResumeAll={actions.handleResumeAll}
          onStopConfig={actions.handleStopConfig}
        />
      </div>

      {/* Overlays */}
      <ConfigInspector
        config={inspectedConfig}
        hardware={hardware}
        settings={settings}
        roles={roles}
        artifact={inspectedArtifact}
        family={inspectedFamily}
        templates={templates}
        loras={loras}
        engines={engines}
        isLoaded={inspectedLoaded}
        onClose={() => setInspectorConfigId(null)}
        onSaveConfig={actions.handleSaveConfig}
        onDeleteConfig={actions.handleDeleteConfig}
        onDuplicateConfig={actions.handleDuplicateConfig}
        onPinToRole={actions.handlePinToRole}
        onUnpinRole={actions.handleUnpinRole}
        allConfigs={configs}
        onToggleLaunch={actions.handleToggleLaunch}
        onOpenVariant={(famId, artId) => {
          setInspectorConfigId(null);
          setSelectedFamilyId(famId);
          setSelectedVariantId(artId);
          setActiveTab("models");
        }}
        onToast={showToast}
      />

      <QuickConnectModal
        open={connectOpen}
        configs={configs}
        roles={roles}
        settings={settings}
        onClose={() => setConnectOpen(false)}
      />

      <CommandPalette
        open={cmdkOpen}
        configs={configs}
        families={families}
        adapters={updates?.adapters ?? []}
        roles={roles}
        onClose={() => setCmdkOpen(false)}
        onNavigateTab={(tab) => setActiveTab(tab)}
        onOpenFamily={(famId) => {
          setSelectedFamilyId(famId);
          setSelectedVariantId(null);
          setActiveTab("models");
        }}
        onOpenEngine={(comp) => {
          setSelectedEngineId(comp);
          setActiveTab("engines");
        }}
        onInspectConfig={(configId) => {
          setInspectorConfigId(configId);
        }}
      />

      {authModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
          <div
            className="ch-card rounded-xl p-5 w-full max-w-md space-y-3 text-xs shadow-2xl border ch-divider"
            style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
          >
            <div className="font-semibold text-sm">Authentication Required</div>
            <p className="text-[var(--ch-muted)]">
              Enter your <code>CHASSIS_ADMIN_TOKEN</code> (from <code>config/secrets.env</code>) to
              start an authenticated browser session.
            </p>
            <input
              type="password"
              value={authTokenInput}
              onChange={(e) => {
                setAuthTokenInput(e.target.value);
                if (authError) setAuthError(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  void handleSubmitAdminToken();
                }
              }}
              placeholder="chs_admin_..."
              autoFocus
              className="w-full px-3 py-2 rounded-lg ch-btn font-mono text-xs"
            />
            {authError && (
              <p className="text-[11px] text-[var(--ch-danger)]">{authError}</p>
            )}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setAuthError(null);
                  setAuthModalOpen(false);
                }}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={authSubmitting || !authTokenInput.trim()}
                onClick={() => void handleSubmitAdminToken()}
                className="px-3 py-1.5 rounded-lg font-semibold ch-btn-primary disabled:opacity-50"
              >
                {authSubmitting ? "Signing in..." : "Sign In"}
              </button>
            </div>
          </div>
        </div>
      )}

      {toastMsg && (
        <div
          className="fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-lg text-xs font-medium shadow-xl border ch-divider"
          style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
        >
          {toastMsg}
        </div>
      )}
    </div>
  );
}
