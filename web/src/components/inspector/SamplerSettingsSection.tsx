import type { Dispatch, SetStateAction } from "react";
import type { EngineSummary, RunConfig } from "../../types/chassis";

export interface SamplerSettingsSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  selectedEngine?: EngineSummary;
  stripParamsDraft: string;
  setStripParamsDraft: (value: string) => void;
  extraArgsDraft: string;
  setExtraArgsDraft: (value: string) => void;
  parseStripParams: (raw: string) => string[];
  parseExtraArgs: (raw: string) => string[];
}

export function SamplerSettingsSection({
  draft,
  setDraft,
  selectedEngine,
  stripParamsDraft,
  setStripParamsDraft,
  extraArgsDraft,
  setExtraArgsDraft,
  parseStripParams,
  parseExtraArgs,
}: SamplerSettingsSectionProps) {
  const updateSampler = <K extends keyof RunConfig["sampler"]>(
    key: K,
    value: RunConfig["sampler"][K],
  ) => {
    setDraft((previous) =>
      previous ? { ...previous, sampler: { ...previous.sampler, [key]: value } } : previous,
    );
  };
  const samplerFields = [
    ["temperature", "Temperature", 0.05, 0, 5],
    ["top_p", "Top P", 0.01, 0, 1],
    ["top_k", "Top K", 1, 0, 500],
    ["min_p", "Min P", 0.01, 0, 1],
    ["repeat_penalty", "Repeat Penalty", 0.05, 0, 3],
    ["presence_penalty", "Presence Pen.", 0.05, -2, 2],
    ["frequency_penalty", "Frequency Pen.", 0.05, -2, 2],
    ["seed", "Seed", 1, -1, 2147483647],
  ] as const;
  const activeSettings = samplerFields
    .filter(([key]) => draft.sampler[key] !== null)
    .map(([key]) => `${key}: ${String(draft.sampler[key])}`);
  const stripCount = parseStripParams(stripParamsDraft).length;
  const extraArgCount = parseExtraArgs(extraArgsDraft).length;
  const tuningKnobs = (selectedEngine?.tuning_knobs ?? []).filter(
    (knob) => knob.name !== "kv_quant" && knob.override_key !== "kv_quant",
  );

  return (
    <div className="space-y-3.5">
      <div className="rounded-lg border ch-divider p-2.5 space-y-1.5">
        <div className="text-[var(--ch-muted)]">Current Settings</div>
        <div className="flex flex-wrap gap-1.5">
          {activeSettings.length > 0 ? (
            activeSettings.map((setting) => (
              <span key={setting} className="px-1.5 py-0.5 rounded ch-pill-ok font-mono text-[10px]">
                {setting}
              </span>
            ))
          ) : (
            <span className="text-[var(--ch-muted)]">No sampler values configured</span>
          )}
          <span className="px-1.5 py-0.5 rounded ch-surface font-mono text-[10px]">
            strip params: {stripCount}
          </span>
          <span className="px-1.5 py-0.5 rounded ch-surface font-mono text-[10px]">
            extra args: {extraArgCount}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono">
        {samplerFields.map(([key, label, step, min, max]) => (
          <label key={key} className="space-y-1 font-sans">
            <span className="text-[var(--ch-muted)]">{label}</span>
            <input
              type="number"
              step={step}
              min={min}
              max={max}
              placeholder="—"
              value={draft.sampler[key] ?? ""}
              onChange={(event) =>
                updateSampler(key, event.target.value === "" ? null : Number(event.target.value))
              }
              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-3 pt-2 border-t ch-divider">
        <label className="space-y-1">
          <span className="text-[var(--ch-muted)]">
            Strip Client Params (comma-separated, e.g. <code>top_p, temperature</code>)
          </span>
          <input
            type="text"
            value={stripParamsDraft}
            onChange={(event) => setStripParamsDraft(event.target.value)}
            onBlur={() =>
              setDraft((previous) =>
                previous
                  ? {
                      ...previous,
                      runtime: {
                        ...previous.runtime,
                        strip_params: parseStripParams(stripParamsDraft),
                      },
                    }
                  : previous,
              )
            }
            className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
          />
        </label>
        <label className="space-y-1">
          <span className="text-[var(--ch-muted)]">Extra Engine CLI Args</span>
          <input
            type="text"
            value={extraArgsDraft}
            onChange={(event) => setExtraArgsDraft(event.target.value)}
            onBlur={() =>
              setDraft((previous) =>
                previous
                  ? {
                      ...previous,
                      runtime: {
                        ...previous.runtime,
                        extra_args: parseExtraArgs(extraArgsDraft),
                      },
                    }
                  : previous,
              )
            }
            placeholder="--flash-attn on --cache-ram 8192"
            className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
          />
        </label>
      </div>

      {tuningKnobs.length > 0 && (
        <div className="space-y-2 pt-3 border-t ch-divider">
          <div className="font-semibold text-[var(--ch-fg)]">
            Engine Tuning Knobs ({selectedEngine?.id})
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {tuningKnobs.map((knob) => {
              const overrideKey = knob.override_key || knob.name;
              const currentValue = draft.runtime.engine_config_overrides[overrideKey];
              const setOverride = (value: unknown) => {
                setDraft((previous) => {
                  if (!previous) return previous;
                  const overrides = { ...previous.runtime.engine_config_overrides };
                  if (value === undefined || value === "") delete overrides[overrideKey];
                  else overrides[overrideKey] = value;
                  return {
                    ...previous,
                    runtime: { ...previous.runtime, engine_config_overrides: overrides },
                  };
                });
              };
              const values = Array.isArray(knob.values) ? knob.values : [];
              const isBoolean = values.length > 0 && values.every((value) => typeof value === "boolean");
              return (
                <label key={knob.name} className="space-y-1">
                  <span className="text-[var(--ch-muted)] flex items-center justify-between">
                    <span className="font-mono">{knob.name}</span>
                    {knob.tier && <span className="text-[10px] uppercase">{knob.tier}</span>}
                  </span>
                  {isBoolean || values.length > 0 ? (
                    <select
                      value={currentValue !== undefined ? String(currentValue) : ""}
                      onChange={(event) => {
                        if (event.target.value === "") {
                          setOverride(undefined);
                          return;
                        }
                        const matched = values.find((value) => String(value) === event.target.value);
                        setOverride(isBoolean ? event.target.value === "true" : matched ?? event.target.value);
                      }}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    >
                      <option value="">default ({String(knob.default ?? "auto")})</option>
                      {(isBoolean ? [true, false] : values).map((value) => (
                        <option key={String(value)} value={String(value)}>{String(value)}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="text"
                      placeholder={knob.default !== undefined ? String(knob.default) : "default"}
                      value={currentValue !== undefined ? String(currentValue) : ""}
                      onChange={(event) => setOverride(event.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                    />
                  )}
                </label>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
