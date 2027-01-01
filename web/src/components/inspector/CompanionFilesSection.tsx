import type { ReactNode } from "react";
import type { Dispatch, SetStateAction } from "react";
import type {
  ChatTemplateRecord,
  CompanionAsset,
  EngineSummary,
  LoraRecord,
  ModelArtifact,
  ModelFamily,
  RunConfig,
} from "../../types/chassis";

const inputClass = "w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono disabled:cursor-not-allowed";

function supportsCompanion(
  engine: EngineSummary | undefined,
  artifactFormat: string | undefined,
  companion: string,
): boolean {
  if (!engine) return false;
  const format = artifactFormat?.toLowerCase();
  if (companion === "template") {
    return engine.accepts.some(
      (rule) => rule.companions?.template && (!format || rule.format.toLowerCase() === format || rule.format.toLowerCase() === "jinja"),
    );
  }
  return engine.accepts.some(
    (rule) =>
      rule.companions?.[companion] &&
      (!format || rule.format.toLowerCase() === format),
  );
}

function companionFileOptions(
  companions: CompanionAsset[],
  kinds: CompanionAsset["kind"][],
): CompanionAsset[] {
  return companions.filter((companion) => kinds.includes(companion.kind));
}

function fileName(path: string): string {
  return path.split("/").pop() || path;
}

function updateEngineOverride(
  setDraft: Dispatch<SetStateAction<RunConfig | null>>,
  key: string,
  value: unknown,
) {
  setDraft((previous) => {
    if (!previous) return previous;
    const overrides = { ...previous.runtime.engine_config_overrides };
    if (value === "" || value === undefined || value === null) delete overrides[key];
    else overrides[key] = value;
    return {
      ...previous,
      runtime: { ...previous.runtime, engine_config_overrides: overrides },
    };
  });
}

interface CompanionRowProps {
  title: string;
  enabled?: boolean;
  onToggle?: (enabled: boolean) => void;
  unavailable?: boolean;
  reason?: string;
  status?: string;
  statusClass?: string;
  detachOnly?: boolean;
  children: ReactNode;
}

function CompanionRow({
  title,
  enabled,
  onToggle,
  unavailable = false,
  reason,
  status,
  statusClass = "ch-pill-ok",
  detachOnly = false,
  children,
}: CompanionRowProps) {
  return (
    <div className={`rounded-lg border ch-divider p-3 space-y-2 ${unavailable ? "opacity-50" : ""}`}>
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {onToggle && (
            <input
              type="checkbox"
              aria-label={`Enable ${title}`}
              checked={Boolean(enabled)}
              disabled={unavailable}
              onChange={(event) => onToggle(event.target.checked)}
              className="shrink-0 cursor-pointer disabled:cursor-not-allowed"
              style={{ accentColor: "var(--ch-accent)" }}
            />
          )}
          <span className="font-medium">{title}</span>
        </div>
        {(reason || status) && (
          <span className={`px-1.5 py-0.5 rounded text-[10px] shrink-0 ${reason ? "ch-pill-warn" : statusClass}`}>
            {reason ?? status}
          </span>
        )}
      </div>
      <div className={unavailable && !detachOnly ? "opacity-50 pointer-events-none" : ""}>{children}</div>
    </div>
  );
}

export interface CompanionFilesSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  selectedEngine?: EngineSummary;
  artifact?: ModelArtifact;
  family?: ModelFamily;
  templates: ChatTemplateRecord[];
  loras: LoraRecord[];
  compatibleLoras: LoraRecord[] | null;
  toggleLora: (loraId: string) => void;
}

export function CompanionFilesSection({
  draft,
  setDraft,
  selectedEngine,
  artifact,
  family,
  templates,
  loras,
  compatibleLoras,
  toggleLora,
}: CompanionFilesSectionProps) {
  const companions = family?.companions ?? [];
  const templateSupported = supportsCompanion(selectedEngine, artifact?.format, "template");
  const drafterSupported = supportsCompanion(selectedEngine, artifact?.format, "drafter");
  const mmprojSupported = supportsCompanion(selectedEngine, artifact?.format, "mmproj");
  const decensorSupported = supportsCompanion(selectedEngine, artifact?.format, "decensor");
  const controlVectorSupported = supportsCompanion(selectedEngine, artifact?.format, "control_vector");
  const abliterationSupported = decensorSupported || controlVectorSupported;

  const abliterationFiles = companionFileOptions(companions, ["abliteration"]);
  const abliterationPath = draft.runtime.abliteration_path ?? "";
  const abliterationAvailable =
    decensorSupported ||
    (controlVectorSupported &&
      (abliterationFiles.length > 0 ||
        Boolean(abliterationPath) ||
        draft.runtime.enable_abliteration === true));
  const abliterationReason = !abliterationSupported
    ? "Not supported by engine"
    : !abliterationAvailable
      ? "No abliteration file found"
      : undefined;
  const abliterationMode = draft.runtime.abliteration_mode ?? "auto";
  const allowAutoDecensor = decensorSupported && abliterationMode !== "control_vector";
  const abliterationFileMissing =
    draft.runtime.enable_abliteration === true &&
    abliterationMode === "control_vector" &&
    (!abliterationPath || abliterationPath === "auto");
  const modeOptions = [
    { value: "auto", label: "Auto", supported: abliterationSupported },
    { value: "decensor", label: "Decensor", supported: decensorSupported },
    { value: "control_vector", label: "Control Vector", supported: controlVectorSupported },
  ] as const;

  const drafterFiles = companionFileOptions(companions, ["drafter"]);
  const drafterPaths = [
    ...drafterFiles.map((companion) => companion.path),
    ...(artifact?.drafter_path ? [artifact.drafter_path] : []),
    ...(draft.runtime.drafter_path ? [draft.runtime.drafter_path] : []),
  ];
  const uniqueDrafterPaths = [...new Set(drafterPaths)];
  const drafterReason = !drafterSupported
    ? "Not supported by engine"
    : uniqueDrafterPaths.length === 0
      ? "No drafter file found"
      : undefined;

  const mmprojFiles = companionFileOptions(companions, ["mmproj", "vision", "media"]);
  const mmprojPaths = [
    ...mmprojFiles.map((companion) => companion.path),
    ...(family?.default_mmproj_path ? [family.default_mmproj_path] : []),
    ...(artifact?.mmproj_path ? [artifact.mmproj_path] : []),
    ...(draft.runtime.mmproj_path ? [draft.runtime.mmproj_path] : []),
  ];
  const uniqueMmprojPaths = [...new Set(mmprojPaths)];
  const mmprojReason = !mmprojSupported
    ? "Not supported by engine"
    : uniqueMmprojPaths.length === 0
      ? "No mmproj file found"
      : undefined;

  const loraCapability = selectedEngine?.lora_capability ?? "unknown";
  const eligibleLoras = compatibleLoras ?? loras;
  const eligibleIds = new Set(eligibleLoras.map((lora) => lora.lora_id));
  const attachedIncompatible = draft.runtime.loaded_loras.filter(
    (loaded) => !eligibleIds.has(loaded.lora_id),
  );
  const loraUnavailable = loraCapability === "none";
  const loraReason = loraUnavailable
    ? "Not supported by engine"
    : eligibleLoras.length === 0 && attachedIncompatible.length === 0
      ? "No compatible LoRAs"
      : undefined;

  return (
    <div className="space-y-2.5">
      <CompanionRow
        title="Chat Template"
        unavailable={!templateSupported}
        reason={!templateSupported ? "Not supported by engine" : undefined}
        status={templateSupported ? "Available" : undefined}
      >
        <select
          aria-label="Chat template"
          value={draft.runtime.chat_template_id ?? ""}
          disabled={!templateSupported}
          onChange={(event) =>
            setDraft({
              ...draft,
              runtime: { ...draft.runtime, chat_template_id: event.target.value || null },
            })
          }
          className={inputClass}
        >
          <option value="">Model Default / Native</option>
          {templates
            .filter(
              (template) =>
                !family ||
                template.family_id === family.family_id ||
                !template.family_id ||
                template.template_id === draft.runtime.chat_template_id,
            )
            .map((template) => (
              <option key={template.template_id} value={template.template_id}>
                {template.name || template.template_id}
              </option>
            ))}
        </select>
      </CompanionRow>

      <CompanionRow
        title="Abliteration / Decensor"
        enabled={draft.runtime.enable_abliteration}
        onToggle={(enabled) =>
          setDraft({
            ...draft,
            runtime: {
              ...draft.runtime,
              enable_abliteration: enabled,
              abliteration_path:
                enabled && (!draft.runtime.abliteration_path || (!allowAutoDecensor && draft.runtime.abliteration_path === "auto"))
                  ? allowAutoDecensor
                    ? "auto"
                    : (abliterationFiles[0]?.path ?? null)
                  : draft.runtime.abliteration_path,
            },
          })
        }
        unavailable={!abliterationAvailable}
        reason={abliterationReason}
        status={!abliterationReason ? (decensorSupported ? "Available" : "File ready") : undefined}
      >
        <div className="space-y-2">
          <select
            aria-label="Abliteration file"
            value={
              abliterationPath === "auto" && !allowAutoDecensor
                ? ""
                : abliterationPath || (allowAutoDecensor ? "auto" : "")
            }
            disabled={!abliterationAvailable || !draft.runtime.enable_abliteration}
            onChange={(event) =>
              setDraft({
                ...draft,
                runtime: { ...draft.runtime, abliteration_path: event.target.value || null },
              })
            }
            className={inputClass}
          >
            {allowAutoDecensor ? (
              <option value="auto">Auto (extract &amp; cache)</option>
            ) : (
              <option value="">Select abliteration file</option>
            )}
            {abliterationFiles.map((companion) => (
              <option key={companion.asset_id} value={companion.path}>
                {companion.name} ({fileName(companion.path)})
              </option>
            ))}
            {abliterationPath &&
              abliterationPath !== "auto" &&
              !abliterationFiles.some((companion) => companion.path === abliterationPath) && (
                <option value={abliterationPath}>{fileName(abliterationPath)}</option>
              )}
          </select>
          {abliterationFileMissing && (
            <p className="text-[11px] text-amber-400">
              Select a control-vector <code>.gguf</code> file — Auto mode only applies to Decensor.
            </p>
          )}
          {draft.runtime.enable_abliteration && abliterationAvailable && (
            <div className="grid grid-cols-2 gap-2">
              <select
                aria-label="Abliteration mode"
                value={abliterationMode}
                onChange={(event) => {
                  const nextMode = event.target.value as "auto" | "decensor" | "control_vector";
                  let nextPath = draft.runtime.abliteration_path ?? null;
                  if (nextMode === "control_vector" && (!nextPath || nextPath === "auto")) {
                    nextPath = abliterationFiles[0]?.path ?? null;
                  } else if (nextMode !== "control_vector" && !nextPath && decensorSupported) {
                    nextPath = "auto";
                  }
                  setDraft({
                    ...draft,
                    runtime: {
                      ...draft.runtime,
                      abliteration_mode: nextMode,
                      abliteration_path: nextPath,
                    },
                  });
                }}
                className={inputClass}
              >
                {modeOptions.map((mode) => (
                  <option key={mode.value} value={mode.value} disabled={!mode.supported}>
                    {mode.label}{!mode.supported ? " — not supported" : ""}
                  </option>
                ))}
              </select>
              <input
                type="number"
                aria-label="Abliteration strength or scale"
                step={0.05}
                min={-5}
                max={5}
                placeholder="Strength / Scale"
                value={draft.runtime.abliteration_scale ?? ""}
                onChange={(event) =>
                  setDraft({
                    ...draft,
                    runtime: {
                      ...draft.runtime,
                      abliteration_scale: event.target.value === "" ? null : Number(event.target.value),
                    },
                  })
                }
                className={inputClass}
              />
            </div>
          )}
        </div>
      </CompanionRow>

      <CompanionRow
        title="Speculative / DFlash Drafter"
        enabled={draft.runtime.enable_drafter}
        onToggle={(enabled) =>
          setDraft({
            ...draft,
            runtime: {
              ...draft.runtime,
              enable_drafter: enabled,
              drafter_path:
                enabled && !draft.runtime.drafter_path
                  ? (uniqueDrafterPaths[0] ?? null)
                  : draft.runtime.drafter_path,
            },
          })
        }
        unavailable={Boolean(drafterReason) && !draft.runtime.enable_drafter}
        reason={drafterReason}
        status={!drafterReason ? "Available" : undefined}
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <select
            aria-label="Drafter file"
            value={draft.runtime.drafter_path ?? ""}
            disabled={!draft.runtime.enable_drafter || (Boolean(drafterReason) && uniqueDrafterPaths.length === 0)}
            onChange={(event) =>
              setDraft({
                ...draft,
                runtime: { ...draft.runtime, drafter_path: event.target.value || null },
              })
            }
            className={`${inputClass} sm:col-span-2`}
          >
            <option value="">Select drafter file</option>
            {uniqueDrafterPaths.map((path) => (
              <option key={path} value={path}>{fileName(path)}</option>
            ))}
          </select>
          {draft.runtime.enable_drafter && (
            <label className="space-y-1 sm:col-span-2">
              <span className="text-[var(--ch-muted)]">Speculation Mode (<code>spec_type</code>)</span>
              <select
                value={String(draft.runtime.engine_config_overrides.spec_type ?? "")}
                onChange={(event) => updateEngineOverride(setDraft, "spec_type", event.target.value)}
                className={inputClass}
              >
                <option value="">Default (auto)</option>
                <option value="draft-dflash">draft-dflash (DFlash)</option>
                <option value="draft-dspark">draft-dspark (DSpark)</option>
                <option value="draft-simple">draft-simple</option>
                <option value="draft-mtp">draft-mtp</option>
                <option value="draft-mtp-adaptive">draft-mtp-adaptive</option>
                <option value="draft-eagle3">draft-eagle3</option>
              </select>
            </label>
          )}
        </div>
      </CompanionRow>

      <CompanionRow
        title="Vision / Multimodal (mmproj)"
        enabled={draft.runtime.enable_vision}
        onToggle={(enabled) =>
          setDraft({
            ...draft,
            runtime: {
              ...draft.runtime,
              enable_vision: enabled,
              mmproj_path:
                enabled && !draft.runtime.mmproj_path
                  ? (uniqueMmprojPaths[0] ?? null)
                  : draft.runtime.mmproj_path,
            },
          })
        }
        unavailable={Boolean(mmprojReason) && !draft.runtime.enable_vision}
        reason={mmprojReason}
        status={!mmprojReason ? "Available" : undefined}
      >
        <select
          aria-label="Vision projection file"
          value={draft.runtime.mmproj_path ?? ""}
          disabled={!draft.runtime.enable_vision || (Boolean(mmprojReason) && uniqueMmprojPaths.length === 0)}
          onChange={(event) =>
            setDraft({
              ...draft,
              runtime: { ...draft.runtime, mmproj_path: event.target.value || null },
            })
          }
          className={inputClass}
        >
          <option value="">
            {uniqueMmprojPaths.length === 0 ? "No mmproj file available" : "Select mmproj file"}
          </option>
          {uniqueMmprojPaths.map((path) => (
            <option key={path} value={path}>{fileName(path)}</option>
          ))}
        </select>
      </CompanionRow>

      <CompanionRow
        title="LoRAs"
        enabled={draft.runtime.loaded_loras.length > 0}
        onToggle={loraUnavailable ? undefined : (enabled) => {
          if (!enabled) {
            setDraft({ ...draft, runtime: { ...draft.runtime, loaded_loras: [] } });
          } else if (draft.runtime.loaded_loras.length === 0 && eligibleLoras.length > 0) {
            setDraft({
              ...draft,
              runtime: {
                ...draft.runtime,
                loaded_loras: [{ id: 0, lora_id: eligibleLoras[0].lora_id, default_scale: 1.0 }],
              },
            });
          }
        }}
        unavailable={loraUnavailable || (eligibleLoras.length === 0 && attachedIncompatible.length === 0)}
        reason={loraReason}
        status={!loraReason ? `${eligibleLoras.length} compatible` : undefined}
        detachOnly={attachedIncompatible.length > 0}
      >
        <div className="flex flex-wrap gap-1.5">
          {loraUnavailable && eligibleLoras.length === 0 && attachedIncompatible.length === 0 && (
            <span className="text-[var(--ch-muted)]">No LoRA controls for this engine</span>
          )}
              {eligibleLoras.map((lora) => {
                const attached = draft.runtime.loaded_loras.some((loaded) => loaded.lora_id === lora.lora_id);
                return (
                  <button
                    key={lora.lora_id}
                    type="button"
                    aria-pressed={attached}
                    disabled={loraUnavailable && !attached}
                    onClick={() => toggleLora(lora.lora_id)}
                className={`px-2.5 py-1 rounded-lg font-mono ${attached ? "ch-btn-primary" : "ch-btn"}`}
              >
                {lora.name}
              </button>
            );
          })}
          {attachedIncompatible.map((loaded) => {
            const record = loras.find((lora) => lora.lora_id === loaded.lora_id);
            return (
              <button
                key={loaded.lora_id}
                type="button"
                onClick={() => toggleLora(loaded.lora_id)}
                title="Incompatible with selected engine or model — click to detach"
                className="px-2.5 py-1 rounded-lg font-mono ch-pill-err"
              >
                {record?.name ?? loaded.lora_id} (incompatible · detach)
              </button>
            );
          })}
        </div>
      </CompanionRow>
    </div>
  );
}
