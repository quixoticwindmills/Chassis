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
    val: RunConfig["sampler"][K],
  ) => {
    setDraft((prev) => (prev ? { ...prev, sampler: { ...prev.sampler, [key]: val } } : prev));
  };
  return (
    <>
<div className="grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono">
  {(
    [
      ["temperature", "Temperature", 0.05, 0, 5],
      ["top_p", "Top P", 0.01, 0, 1],
      ["top_k", "Top K", 1, 0, 500],
      ["min_p", "Min P", 0.01, 0, 1],
      ["repeat_penalty", "Repeat Penalty", 0.05, 0, 3],
      ["presence_penalty", "Presence Pen.", 0.05, -2, 2],
      ["frequency_penalty", "Frequency Pen.", 0.05, -2, 2],
      ["seed", "Seed", 1, -1, 2147483647],
    ] as const
  ).map(([key, label, step, min, max]) => (
    <label key={key} className="space-y-1 font-sans">
      <span className="text-[var(--ch-muted)]">{label}</span>
      <input
        type="number"
        step={step}
        min={min}
        max={max}
        placeholder="default"
        value={draft.sampler[key] ?? ""}
        onChange={(e) =>
          updateSampler(key, e.target.value === "" ? null : Number(e.target.value))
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
      onChange={(e) => setStripParamsDraft(e.target.value)}
      onBlur={() =>
        setDraft((prev) =>
          prev
            ? {
                ...prev,
                runtime: {
                  ...prev.runtime,
                  strip_params: parseStripParams(stripParamsDraft),
                },
              }
            : prev,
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
      onChange={(e) => setExtraArgsDraft(e.target.value)}
      onBlur={() =>
        setDraft((prev) =>
          prev
            ? {
                ...prev,
                runtime: {
                  ...prev.runtime,
                  extra_args: parseExtraArgs(extraArgsDraft),
                },
              }
            : prev,
        )
      }
      placeholder="--flash-attn on --cache-ram 8192"
      className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
    />
  </label>
</div>

{(selectedEngine?.tuning_knobs ?? []).filter(
  (k) => k.name !== "kv_quant" && k.override_key !== "kv_quant",
).length > 0 && (
  <div className="space-y-2 pt-3 border-t ch-divider">
    <div className="font-semibold text-[var(--ch-fg)]">
      Engine Tuning Knobs ({selectedEngine?.id})
    </div>
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
      {(selectedEngine?.tuning_knobs ?? [])
        .filter((k) => k.name !== "kv_quant" && k.override_key !== "kv_quant")
        .map((knob) => {
          const overrideKey = knob.override_key || knob.name;
          const currentVal = draft.runtime.engine_config_overrides[overrideKey];
          const setOverride = (val: unknown) => {
            setDraft((prev) => {
              if (!prev) return prev;
              const nextOverrides = { ...prev.runtime.engine_config_overrides };
              if (val === undefined || val === "") {
                delete nextOverrides[overrideKey];
              } else {
                nextOverrides[overrideKey] = val;
              }
              return {
                ...prev,
                runtime: {
                  ...prev.runtime,
                  engine_config_overrides: nextOverrides,
                },
              };
            });
          };
          const values = Array.isArray(knob.values) ? knob.values : [];
          const isBool =
            values.length > 0 && values.every((v) => typeof v === "boolean");
          return (
            <label key={knob.name} className="space-y-1">
              <span className="text-[var(--ch-muted)] flex items-center justify-between">
                <span className="font-mono">{knob.name}</span>
                {knob.tier && (
                  <span className="text-[10px] uppercase">{knob.tier}</span>
                )}
              </span>
              {isBool ? (
                <select
                  value={
                    currentVal === true
                      ? "true"
                      : currentVal === false
                        ? "false"
                        : ""
                  }
                  onChange={(e) =>
                    setOverride(
                      e.target.value === ""
                        ? undefined
                        : e.target.value === "true",
                    )
                  }
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                >
                  <option value="">default ({String(knob.default ?? "auto")})</option>
                  <option value="true">true</option>
                  <option value="false">false</option>
                </select>
              ) : values.length > 0 ? (
                <select
                  value={currentVal !== undefined ? String(currentVal) : ""}
                  onChange={(e) => {
                    if (e.target.value === "") {
                      setOverride(undefined);
                      return;
                    }
                    const matched = values.find((v) => String(v) === e.target.value);
                    setOverride(matched !== undefined ? matched : e.target.value);
                  }}
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                >
                  <option value="">default ({String(knob.default ?? "auto")})</option>
                  {values.map((v) => (
                    <option key={String(v)} value={String(v)}>
                      {String(v)}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  placeholder={
                    knob.default !== undefined ? String(knob.default) : "default"
                  }
                  value={currentVal !== undefined ? String(currentVal) : ""}
                  onChange={(e) => setOverride(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
                />
              )}
            </label>
          );
        })}
    </div>
  </div>
)}

    </>
  );
}
