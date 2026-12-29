import {
  Activity,
  Box,
  Gauge,
  Globe,
  LayoutGrid,
  PanelLeftClose,
  PanelLeftOpen,
  Plug,
  Settings,
  Zap,
} from "lucide-react";
import type { CoreTab, PluginDescriptor, ThemeId } from "../types/chassis";

interface SidebarProps {
  activeTab: CoreTab;
  plugins: PluginDescriptor[];
  theme: ThemeId;
  runningCount: number;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectTab: (tab: CoreTab) => void;
  onChangeTheme: (theme: ThemeId) => void;
}

const MAIN_ITEMS: { id: CoreTab; label: string; icon: typeof LayoutGrid; showRunningBadge?: boolean }[] = [
  { id: "launchpad", label: "Launchpad", icon: LayoutGrid, showRunningBadge: true },
  { id: "models", label: "Models", icon: Box },
  { id: "engines", label: "Engines", icon: Zap },
  { id: "benchmarks", label: "Benchmarks", icon: Gauge },
  { id: "rig", label: "Rig", icon: Activity },
  { id: "network", label: "Network", icon: Globe },
];

export function Sidebar({
  activeTab,
  plugins,
  theme,
  runningCount,
  collapsed,
  onToggleCollapse,
  onSelectTab,
  onChangeTheme,
}: SidebarProps) {
  return (
    <>
      {/* Mobile Horizontal Nav */}
      <nav
        className="md:hidden border-b ch-divider px-3 py-1.5 flex items-center gap-1 overflow-x-auto whitespace-nowrap text-xs shrink-0"
        style={{ backgroundColor: "var(--ch-sidebar)" }}
      >
        {[...MAIN_ITEMS, { id: "settings" as CoreTab, label: "Settings", icon: Settings }].map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => onSelectTab(item.id)}
            className={`px-3 py-1.5 rounded-lg font-medium ${activeTab === item.id ? "ch-nav-active" : "text-[var(--ch-muted)]"}`}
          >
            {item.label}
          </button>
        ))}
        {plugins.map((p) => {
          const tabId: CoreTab = `plugin:${p.id}`;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectTab(tabId)}
              className={`px-3 py-1.5 rounded-lg font-medium ${activeTab === tabId ? "ch-nav-active" : "text-[var(--ch-muted)]"}`}
            >
              {p.tab_label || p.name}
            </button>
          );
        })}
      </nav>

      {/* Apollo-style Collapsible Left Navigation Rail */}
      <nav
        className={`hidden md:flex flex-col ${
          collapsed ? "w-14" : "w-44"
        } shrink-0 border-r ch-divider p-2 justify-between transition-all duration-150 overflow-y-auto`}
        style={{ backgroundColor: "var(--ch-sidebar)" }}
      >
        <div className="space-y-1">
          {MAIN_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            const badge = item.showRunningBadge && runningCount > 0 ? runningCount : undefined;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                title={collapsed ? item.label : undefined}
                className={`relative w-full flex items-center ${
                  collapsed ? "justify-center px-2" : "justify-between px-3"
                } rounded-lg py-2 text-xs font-medium transition border ${
                  isActive ? "ch-nav-active" : "ch-btn-ghost border-transparent"
                }`}
                style={
                  isActive
                    ? { borderColor: "color-mix(in srgb, var(--ch-accent) 30%, transparent)" }
                    : undefined
                }
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Icon className="h-4 w-4 shrink-0" />
                  {!collapsed && <span className="truncate">{item.label}</span>}
                </span>
                {!collapsed && badge !== undefined && (
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[10px] font-mono leading-none"
                    style={{
                      backgroundColor: "color-mix(in srgb, var(--ch-success) 18%, transparent)",
                      color: "var(--ch-success)",
                    }}
                  >
                    {badge}
                  </span>
                )}
                {collapsed && badge !== undefined && (
                  <span
                    className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: "var(--ch-success)" }}
                  />
                )}
              </button>
            );
          })}

          {plugins.length > 0 && (
            <div className="pt-3 mt-2 border-t ch-divider space-y-1">
              {!collapsed && (
                <div className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ch-muted)]">
                  Plugins
                </div>
              )}
              {plugins.map((p) => {
                const tabId: CoreTab = `plugin:${p.id}`;
                const isActive = activeTab === tabId;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => onSelectTab(tabId)}
                    title={collapsed ? p.tab_label || p.name : undefined}
                    className={`w-full flex items-center ${
                      collapsed ? "justify-center px-2" : "gap-2.5 px-3"
                    } rounded-lg py-2 text-xs font-medium transition border ${
                      isActive ? "ch-nav-active" : "ch-btn-ghost border-transparent"
                    }`}
                    style={
                      isActive
                        ? { borderColor: "color-mix(in srgb, var(--ch-accent) 30%, transparent)" }
                        : undefined
                    }
                  >
                    <Plug className="h-4 w-4 shrink-0" />
                    {!collapsed && <span className="truncate">{p.tab_label || p.name}</span>}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Bottom: Settings, Theme switcher, Collapse rail */}
        <div className="space-y-1 border-t ch-divider pt-2">
          <button
            type="button"
            onClick={() => onSelectTab("settings")}
            title={collapsed ? "Settings" : undefined}
            className={`w-full flex items-center ${
              collapsed ? "justify-center px-2" : "gap-2.5 px-3"
            } rounded-lg py-2 text-xs font-medium transition border ${
              activeTab === "settings" ? "ch-nav-active" : "ch-btn-ghost border-transparent"
            }`}
            style={
              activeTab === "settings"
                ? { borderColor: "color-mix(in srgb, var(--ch-accent) 30%, transparent)" }
                : undefined
            }
          >
            <Settings className="h-4 w-4 shrink-0" />
            {!collapsed && <span>Settings</span>}
          </button>

          {!collapsed && (
            <div className="px-2 pt-1 pb-0.5">
              <select
                aria-label="Theme"
                value={theme}
                onChange={(e) => onChangeTheme(e.target.value as ThemeId)}
                className="w-full rounded-md px-2 py-1 ch-btn text-[11px] cursor-pointer text-[var(--ch-muted)]"
              >
                <option value="dark">Dark</option>
                <option value="light">Light</option>
                <option value="catppuccin">Catppuccin</option>
                <option value="tokyo-night">Tokyo Night</option>
                <option value="nord">Nord</option>
              </select>
            </div>
          )}

          <button
            type="button"
            onClick={onToggleCollapse}
            title={collapsed ? "Expand navigation" : "Collapse navigation"}
            className={`w-full flex items-center ${
              collapsed ? "justify-center px-2" : "gap-2.5 px-3"
            } rounded-lg py-1.5 text-[11px] ch-btn-ghost`}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-3.5 w-3.5 shrink-0" />
            ) : (
              <>
                <PanelLeftClose className="h-3.5 w-3.5 shrink-0" />
                <span>Collapse</span>
              </>
            )}
          </button>
        </div>
      </nav>
    </>
  );
}
