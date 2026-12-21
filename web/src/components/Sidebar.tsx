import {
  BarChart3,
  Box,
  Cpu,
  LayoutGrid,
  Plug,
  Settings,
  Zap,
} from "lucide-react";
import type { CoreTab, PluginDescriptor, ThemeId } from "../types/chassis";

interface SidebarProps {
  activeTab: CoreTab;
  plugins: PluginDescriptor[];
  theme: ThemeId;
  onSelectTab: (tab: CoreTab) => void;
  onChangeTheme: (theme: ThemeId) => void;
}

const CORE_ITEMS: { id: CoreTab; label: string; icon: typeof LayoutGrid }[] = [
  { id: "launchpad", label: "Launchpad", icon: LayoutGrid },
  { id: "models", label: "Models", icon: Box },
  { id: "engines", label: "Engines", icon: Zap },
  { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
  { id: "rig", label: "Rig", icon: Cpu },
  { id: "settings", label: "Settings", icon: Settings },
];

export function Sidebar({
  activeTab,
  plugins,
  theme,
  onSelectTab,
  onChangeTheme,
}: SidebarProps) {
  return (
    <>
      {/* Mobile Horizontal Nav */}
      <nav
        className="md:hidden border-b ch-divider px-3 py-1.5 flex items-center gap-1 overflow-x-auto whitespace-nowrap text-xs"
        style={{ backgroundColor: "var(--ch-sidebar)" }}
      >
        {CORE_ITEMS.map((item) => (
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

      {/* Desktop Slim Rail */}
      <aside
        className="hidden md:flex flex-col w-48 shrink-0 border-r ch-divider p-3 justify-between"
        style={{ backgroundColor: "var(--ch-sidebar)" }}
      >
        <div className="space-y-5">
          <div className="space-y-0.5">
            {CORE_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTab(item.id)}
                  className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs transition ${
                    isActive ? "ch-nav-active" : "ch-btn-ghost"
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>

          {plugins.length > 0 && (
            <div className="pt-4 border-t ch-divider">
              <div className="px-2.5 pb-1.5 text-[11px] font-medium uppercase tracking-wider text-[var(--ch-muted)]">
                Plugins
              </div>
              <div className="space-y-0.5">
                {plugins.map((p) => {
                  const tabId: CoreTab = `plugin:${p.id}`;
                  const isActive = activeTab === tabId;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => onSelectTab(tabId)}
                      className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs transition ${
                        isActive ? "ch-nav-active" : "ch-btn-ghost"
                      }`}
                    >
                      <Plug className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{p.tab_label || p.name}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Quiet Quick Theme Switcher */}
        <div className="pt-3 border-t ch-divider px-2 space-y-1 text-xs">
          <label htmlFor="sidebar-theme-select" className="block text-[var(--ch-muted)]">
            Theme
          </label>
          <select
            id="sidebar-theme-select"
            value={theme}
            onChange={(e) => onChangeTheme(e.target.value as ThemeId)}
            className="w-full rounded-md px-2 py-1 ch-btn text-xs cursor-pointer"
          >
            <option value="dark">Dark</option>
            <option value="light">Light</option>
            <option value="catppuccin">Catppuccin</option>
            <option value="tokyo-night">Tokyo Night</option>
            <option value="nord">Nord</option>
          </select>
        </div>
      </aside>
    </>
  );
}
