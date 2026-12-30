import type { Dispatch, SetStateAction } from "react";
import type {
  ChatTemplateRecord,
  EngineSummary,
  GpuInfo,
  LoraRecord,
  ModelArtifact,
  ModelFamily,
  RolesConfig,
  RunConfig,
} from "../../types/chassis";
import { Check } from "lucide-react";
import { resolveRoleColor } from "../../utils/format";

export interface HardwareAndRuntimeSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  gpus: GpuInfo[];
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  compatibleLoras: LoraRecord[] | null;
  selectedEngine?: EngineSummary;
  artifact?: ModelArtifact;
  family?: ModelFamily;
  roles: RolesConfig | null;
  toggleGpuPool: (pool: string) => void;
  toggleLora: (loraId: string) => void;
  onPinToRole: (roleId: string, configId: string) => Promise<void>;
  onUnpinRole?: (roleId: string) => Promise<void>;
  onToast: (msg: string) => void;
}

export function HardwareAndRuntimeSection({
  draft,
  setDraft,
  gpus,
  templates,
  loras,
  compatibleLoras,
  selectedEngine,
  artifact,
  family,
  roles,
  toggleGpuPool,
  toggleLora,
  onPinToRole,
  onUnpinRole,
  onToast,
}: HardwareAndRuntimeSectionProps) {
  const apiRoles = roles?.roles ?? [];
  return (
    <>
{/* GPU Placement */}
{gpus.length > 0 && (
  <div className="space-y-1.5 pt-2 border-t ch-divider">
    <div className="text-[var(--ch-muted)]">Target GPUs</div>
    <div className="flex flex-wrap gap-2">
      {gpus.map((g) => {
        const active = draft.placement.gpus.some((b) => b.pool === g.pool);
        return (
          <button
            key={g.gpu_uuid}
            type="button"
            onClick={() => toggleGpuPool(g.pool)}
            className={`px-2.5 py-1 rounded-lg border font-mono ${
              active ? "ch-btn-primary" : "ch-btn"
            }`}
          >
            {g.pool} · {g.name}
          </button>
        );
      })}
    </div>
  </div>
)}

{/* Template & Sandbox */}
<div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t ch-divider">
  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Chat Template Override</span>
    <select
      value={draft.runtime.chat_template_id ?? ""}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: {
            ...draft.runtime,
            chat_template_id: e.target.value || null,
          },
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    >
      <option value="">Model Default / Native</option>
      {templates.map((t) => (
        <option key={t.template_id} value={t.template_id}>
          {t.name}
        </option>
      ))}
    </select>
  </label>
  <label className="space-y-1">
    <span className="text-[var(--ch-muted)]">Sandbox Profile</span>
    <select
      value={draft.sandbox_profile}
      onChange={(e) =>
        setDraft({
          ...draft,
          sandbox_profile: e.target.value as RunConfig["sandbox_profile"],
        })
      }
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
    >
      <option value="direct">Direct (systemd / Job Object)</option>
      <option value="linux_bwrap_offline">Linux bwrap (--unshare-net)</option>
    </select>
  </label>
</div>

{/* Vision / mmproj Multimodal Control */}
<div className="pt-2 border-t ch-divider space-y-2">
  <label className="inline-flex items-center gap-2 cursor-pointer">
    <input
      type="checkbox"
      checked={draft.runtime.enable_vision}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: { ...draft.runtime, enable_vision: e.target.checked },
        })
      }
      style={{ accentColor: "var(--ch-accent)" }}
    />
    <span>
      Enable Vision / Multimodal (mmproj)
      {!draft.runtime.mmproj_path &&
        !family?.default_mmproj_path &&
        !(family?.companions ?? []).some(
          (c) => c.kind === "mmproj" || c.kind === "vision" || c.kind === "media",
        ) && (
          <span className="ml-1.5 text-[11px] text-[var(--ch-muted)]">
            (no mmproj attached)
          </span>
        )}
    </span>
  </label>
  {draft.runtime.enable_vision && (
    <label className="block space-y-1">
      <span className="text-[var(--ch-muted)]">mmproj / Vision File Override</span>
      <select
        value={draft.runtime.mmproj_path ?? ""}
        onChange={(e) =>
          setDraft({
            ...draft,
            runtime: { ...draft.runtime, mmproj_path: e.target.value || null },
          })
        }
        className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
      >
        <option value="">
          Model Family / Variant Default
          {family?.default_mmproj_path
            ? ` (${family.default_mmproj_path.split("/").pop()})`
            : ""}
        </option>
        {(family?.companions ?? [])
          .filter(
            (c) => c.kind === "mmproj" || c.kind === "vision" || c.kind === "media",
          )
          .map((c) => (
            <option key={c.asset_id} value={c.path}>
              {c.name} ({c.kind})
            </option>
          ))}
      </select>
    </label>
  )}
</div>

{/* Speculative / DFlash Drafter Control */}
<div className="pt-2 border-t ch-divider space-y-2">
  <label className="inline-flex items-center gap-2 cursor-pointer">
    <input
      type="checkbox"
      checked={Boolean(draft.runtime.enable_drafter)}
      onChange={(e) =>
        setDraft({
          ...draft,
          runtime: {
            ...draft.runtime,
            enable_drafter: e.target.checked,
          },
        })
      }
      style={{ accentColor: "var(--ch-accent)" }}
    />
    <span>Enable Speculative / DFlash Drafter</span>
  </label>
  {draft.runtime.enable_drafter && (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
      <label className="block space-y-1 sm:col-span-2">
        <span className="text-[var(--ch-muted)]">Drafter Model Path</span>
        <input
          type="text"
          value={draft.runtime.drafter_path ?? ""}
          onChange={(e) =>
            setDraft({
              ...draft,
              runtime: { ...draft.runtime, drafter_path: e.target.value || null },
            })
          }
          placeholder={artifact?.drafter_path || "/path/to/dflash-draft-model.gguf"}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        />
        {(family?.companions ?? []).some((c) => c.kind === "drafter") && (
          <div className="flex flex-wrap gap-1 pt-1">
            {(family?.companions ?? [])
              .filter((c) => c.kind === "drafter")
              .map((c) => (
                <button
                  key={c.asset_id}
                  type="button"
                  onClick={() =>
                    setDraft({
                      ...draft,
                      runtime: {
                        ...draft.runtime,
                        enable_drafter: true,
                        drafter_path: c.path,
                      },
                    })
                  }
                  className={`px-2 py-0.5 rounded text-[11px] font-mono ${
                    draft.runtime.drafter_path === c.path
                      ? "ch-btn-primary"
                      : "ch-btn"
                  }`}
                >
                  {c.name}
                </button>
              ))}
          </div>
        )}
      </label>
      <label className="block space-y-1 sm:col-span-2">
        <span className="text-[var(--ch-muted)]">
          Speculation Mode (<code>spec_type</code>)
        </span>
        <select
          value={String(draft.runtime.engine_config_overrides?.spec_type ?? "")}
          onChange={(e) => {
            const nextOverrides = { ...draft.runtime.engine_config_overrides };
            if (!e.target.value) delete nextOverrides.spec_type;
            else nextOverrides.spec_type = e.target.value;
            setDraft({
              ...draft,
              runtime: {
                ...draft.runtime,
                engine_config_overrides: nextOverrides,
              },
            });
          }}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        >
          <option value="">default (auto)</option>
          <option value="draft-dflash">draft-dflash (DFlash)</option>
          <option value="draft-dspark">draft-dspark (DSpark)</option>
          <option value="draft-simple">draft-simple</option>
          <option value="draft-mtp">draft-mtp</option>
          <option value="draft-mtp-adaptive">draft-mtp-adaptive</option>
          <option value="draft-eagle3">draft-eagle3</option>
        </select>
      </label>
    </div>
  )}
</div>

{(loras.length > 0 || draft.runtime.loaded_loras.length > 0) &&
  (() => {
    const loraCap = selectedEngine?.lora_capability ?? "unknown";
    const eligible = compatibleLoras !== null ? compatibleLoras : loras;
    const eligibleIds = new Set(eligible.map((l) => l.lora_id));
    const attachedIncompatible = draft.runtime.loaded_loras.filter(
      (x) => !eligibleIds.has(x.lora_id),
    );
    return (
      <div className="space-y-1.5 pt-2 border-t ch-divider">
        <div className="flex items-center justify-between gap-2 text-[var(--ch-muted)]">
          <span>Attached LoRAs</span>
          {loraCap === "none" ? (
            <span className="px-1.5 py-0.5 rounded ch-pill-warn text-[10px]">
              Engine does not support LoRA
            </span>
          ) : compatibleLoras !== null ? (
            <span className="text-[10px]">
              {eligible.length} of {loras.length} compatible
            </span>
          ) : null}
        </div>
        {eligible.length === 0 && attachedIncompatible.length === 0 ? (
          <div className="text-[11px] text-[var(--ch-muted)]">
            {loraCap === "none"
              ? `${draft.engine_component} does not support LoRA adapters.`
              : "No compatible LoRAs match this model architecture and engine."}
          </div>
        ) : (
          <div className="flex flex-wrap gap-1.5">
            {eligible.map((l) => {
              const attached = draft.runtime.loaded_loras.some(
                (x) => x.lora_id === l.lora_id,
              );
              return (
                <button
                  key={l.lora_id}
                  type="button"
                  onClick={() => toggleLora(l.lora_id)}
                  className={`px-2.5 py-1 rounded-lg font-mono ${
                    attached ? "ch-btn-primary" : "ch-btn"
                  }`}
                >
                  {l.name}
                </button>
              );
            })}
            {attachedIncompatible.map((x) => {
              const rec = loras.find((l) => l.lora_id === x.lora_id);
              return (
                <button
                  key={x.lora_id}
                  type="button"
                  onClick={() => toggleLora(x.lora_id)}
                  title="Incompatible with selected engine or model — click to detach"
                  className="px-2.5 py-1 rounded-lg font-mono ch-pill-err"
                >
                  {rec?.name ?? x.lora_id} (incompatible · detach)
                </button>
              );
            })}
          </div>
        )}
      </div>
    );
  })()}

<div className="pt-2 border-t ch-divider space-y-2">
  <div className="text-[var(--ch-muted)]">API Roles using this Config</div>
  {apiRoles.length === 0 && (
    <div className="text-[var(--ch-muted)]">No API Roles defined yet.</div>
  )}
  {apiRoles.map((r) => {
    const pinned = r.config_id === draft.config_id;
    const roleCol = resolveRoleColor(r.color);
    return (
      <div key={r.id} className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-2">
          <span
            className="w-1 h-4 rounded-full shrink-0"
            style={{ backgroundColor: roleCol }}
          />
          <span>{r.label}</span>
          <code className="text-[var(--ch-muted)]">{r.id}</code>
        </span>
        <button
          type="button"
          onClick={async () => {
            try {
              await (pinned && onUnpinRole
                ? onUnpinRole(r.id)
                : onPinToRole(r.id, draft.config_id));
            } catch (err) {
              onToast(
                `${pinned ? "Unpin" : "Pin"} failed: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
          }}
          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ${
            pinned ? "ch-pill-ok font-semibold" : "ch-btn"
          }`}
        >
          {pinned && <Check className="w-3.5 h-3.5" />}
          {pinned ? "Pinned" : "Pin"}
        </button>
      </div>
    );
  })}
</div>

    </>
  );
}
