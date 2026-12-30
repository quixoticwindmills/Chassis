import { Plus, Search, Star, X } from "lucide-react";
import type { ApiRole, ModelArtifact, RunConfig } from "../../types/chassis";
import { findRoleByTag, fmtCtx, resolveRoleColor } from "../../utils/format";

export interface ConfigPickerModalProps {
  picker: { role: ApiRole; mode: "pin" | "bench" };
  pickerCandidates: RunConfig[];
  pickerSearch: string;
  busy: string | null;
  artifacts: ModelArtifact[];
  apiRoles: ApiRole[];
  onPickerSearchChange: (next: string) => void;
  onClose: () => void;
  onCreateConfig: () => void;
  doPin: (roleId: string, configId: string) => Promise<void>;
  doToggleTag: (config: RunConfig, roleId: string, add: boolean) => Promise<void>;
}

export function ConfigPickerModal({
  picker,
  pickerCandidates,
  pickerSearch,
  busy,
  artifacts,
  apiRoles,
  onPickerSearchChange,
  onClose,
  onCreateConfig,
  doPin,
  doToggleTag,
}: ConfigPickerModalProps) {
  return (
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
      if (e.target === e.currentTarget) onClose();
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
          onClick={() => onClose()}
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
            onChange={(e) => onPickerSearchChange(e.target.value)}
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
                onClose();
                onCreateConfig();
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
                    onClose();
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
  );
}
