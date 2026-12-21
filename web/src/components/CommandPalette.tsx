import { useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import type {
  AdapterMeta,
  CoreTab,
  ModelFamily,
  RolesConfig,
  SlotConfig,
} from "../types/chassis";

interface CommandItem {
  group: string;
  label: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  slots: SlotConfig[];
  families: ModelFamily[];
  adapters: AdapterMeta[];
  roles: RolesConfig | null;
  onClose: () => void;
  onNavigateTab: (tab: CoreTab) => void;
  onOpenFamily: (familyId: string) => void;
  onOpenEngine: (component: string) => void;
  onInspectSlot: (slotId: string) => void;
  onActivateMode: (modeId: string) => void;
}

export function CommandPalette({
  open,
  slots,
  families,
  adapters,
  roles,
  onClose,
  onNavigateTab,
  onOpenFamily,
  onOpenEngine,
  onInspectSlot,
  onActivateMode,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  if (!open) return null;

  const items: CommandItem[] = [
    ...(["launchpad", "models", "engines", "benchmarks", "rig", "settings"] as CoreTab[]).map(
      (id) => ({
        group: "Tab",
        label: `Go to ${id.charAt(0).toUpperCase() + id.slice(1)}`,
        run: () => onNavigateTab(id),
      }),
    ),
    ...families.map((f) => ({
      group: "Model Family",
      label: `${f.name} (${f.variants.length} variant${f.variants.length === 1 ? "" : "s"})`,
      run: () => onOpenFamily(f.family_id),
    })),
    ...slots.map((s) => ({
      group: "Launch Config",
      label: s.display_name || s.slot_id,
      run: () => onInspectSlot(s.slot_id),
    })),
    ...adapters.map((a) => ({
      group: "Engine",
      label: a.component,
      run: () => onOpenEngine(a.component),
    })),
    ...Object.entries(roles?.modes ?? {}).map(([id, m]) => ({
      group: "Rig Mode",
      label: `Switch to ${m.label}`,
      run: () => onActivateMode(id),
    })),
  ];

  const q = query.trim().toLowerCase();
  const filtered = q
    ? items.filter((it) => `${it.group} ${it.label}`.toLowerCase().includes(q))
    : items;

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
            placeholder="Jump to tab, model family, launch config, engine, or rig mode..."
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
                type="button"
                onClick={() => {
                  it.run();
                  onClose();
                }}
                className="w-full flex items-center justify-between px-3 py-2 rounded-lg ch-btn-ghost text-left"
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
