import { useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import type { AdapterMeta, CoreTab, ModelFamily, RolesConfig, RunConfig } from "../types/chassis";

interface CommandItem {
  group: string;
  label: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  configs: RunConfig[];
  families: ModelFamily[];
  adapters: AdapterMeta[];
  roles: RolesConfig | null;
  onClose: () => void;
  onNavigateTab: (tab: CoreTab) => void;
  onOpenFamily: (familyId: string) => void;
  onOpenEngine: (component: string) => void;
  onInspectConfig: (configId: string) => void;
}

export function CommandPalette({
  open,
  configs,
  families,
  adapters,
  roles,
  onClose,
  onNavigateTab,
  onOpenFamily,
  onOpenEngine,
  onInspectConfig,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIndex(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      e.preventDefault();
      e.stopPropagation();
      onClose();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    itemRefs.current[activeIndex]?.scrollIntoView({ block: "nearest" });
  }, [open, activeIndex]);

  if (!open) return null;

  const items: CommandItem[] = [
    ...(["launchpad", "models", "engines", "benchmarks", "rig", "network", "settings"] as CoreTab[]).map(
      (id) => ({
        group: "Tab",
        label: `Go to ${id.charAt(0).toUpperCase() + id.slice(1)}`,
        run: () => onNavigateTab(id),
      }),
    ),
    ...(roles?.roles ?? []).map((r) => ({
      group: "API Role",
      label: `${r.label} (${r.id})${r.config_id ? ` → ${r.config_id}` : " (unpinned)"}`,
      run: () => onNavigateTab("launchpad"),
    })),
    ...configs.map((c) => ({
      group: "Config",
      label: c.display_name || c.config_id,
      run: () => onInspectConfig(c.config_id),
    })),
    ...families.map((f) => ({
      group: "Model Family",
      label: `${f.name} (${f.variants.length} variants)`,
      run: () => onOpenFamily(f.family_id),
    })),
    ...adapters.map((a) => ({
      group: "Engine",
      label: a.component,
      run: () => onOpenEngine(a.component),
    })),
  ];

  const q = query.trim().toLowerCase();
  const filtered = q
    ? items.filter((it) => `${it.group} ${it.label}`.toLowerCase().includes(q))
    : items;

  const runItem = (idx: number) => {
    const item = filtered[idx];
    if (!item) return;
    item.run();
    onClose();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (filtered.length === 0) return;
      setActiveIndex((cur) => (cur + 1) % filtered.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (filtered.length === 0) return;
      setActiveIndex((cur) => (cur - 1 + filtered.length) % filtered.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      runItem(activeIndex);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-20 px-4"
      style={{ backgroundColor: "rgba(0,0,0,0.5)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-lg rounded-xl border ch-divider overflow-hidden shadow-2xl"
        style={{ backgroundColor: "var(--ch-card)" }}
      >
        <div className="flex items-center gap-2.5 px-4 py-3 border-b ch-divider">
          <Search className="w-4 h-4 text-[var(--ch-muted)]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Jump to tab, API role, config, model family, or engine..."
            className="flex-1 bg-transparent outline-none text-sm"
          />
          <kbd className="text-xs font-mono text-[var(--ch-muted)]">ESC</kbd>
        </div>
        <div className="max-h-72 overflow-y-auto p-1.5 space-y-0.5 text-xs">
          {filtered.length === 0 ? (
            <div className="px-3 py-6 text-center text-[var(--ch-muted)]">No matches</div>
          ) : (
            filtered.map((it, idx) => (
              <button
                key={`${it.group}-${it.label}-${idx}`}
                ref={(el) => {
                  itemRefs.current[idx] = el;
                }}
                type="button"
                onClick={() => runItem(idx)}
                onMouseEnter={() => setActiveIndex(idx)}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-left ${
                  idx === activeIndex ? "ch-card" : "ch-btn-ghost"
                }`}
              >
                <span className="text-[var(--ch-fg)]">{it.label}</span>
                <span className="text-[var(--ch-muted)]">{it.group}</span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
