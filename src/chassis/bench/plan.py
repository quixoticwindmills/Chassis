"""Benchmark profile loading and tuning-knob expansion helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from chassis.core.models import HardwareProfile, KvQuant, RunConfig
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter
from chassis.engines.declarative import eval_native_template

PROFILES_DIR = Path(__file__).parent / "profiles"


@dataclass
class BenchProfile:
    name: str
    description: str = ""
    warmup_tokens: int = 128
    gen_tokens: int = 96
    passes: int = 1
    concurrencies: list[int] = field(default_factory=lambda: [1])
    fill_ratios: list[float] = field(default_factory=lambda: [0.10, 0.50])
    context_ladder: list[int] = field(default_factory=lambda: [8192, 16384, 32768, 65536])
    measure_prefix_restore: bool = False
    run_sanity_gate: bool = True
    power_limits_w: list[int] = field(default_factory=list)


def load_bench_profile(name: str, workspace: Workspace | None = None) -> BenchProfile:
    """Load a benchmark profile from `CHASSIS_HOME/config/bench_profiles/` or bundled defaults."""
    safe_name = validate_safe_segment(name, field_name="profile_name", allow_dot_inside=True)
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(
            safe_resolve_under(workspace.bench_profiles_dir, f"{safe_name}.yaml", allow_self=False)
        )
    candidates.append(safe_resolve_under(PROFILES_DIR, f"{safe_name}.yaml", allow_self=False))

    for path in candidates:
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return BenchProfile(
                name=str(data.get("name", name)),
                description=str(data.get("description", "")),
                warmup_tokens=int(data.get("warmup_tokens", 128)),
                gen_tokens=int(data.get("gen_tokens", 96)),
                passes=int(data.get("passes", 1)),
                concurrencies=[int(c) for c in data.get("concurrencies", [1])],
                fill_ratios=[float(r) for r in data.get("fill_ratios", [0.10, 0.50])],
                context_ladder=[int(c) for c in data.get("context_ladder", [8192, 16384, 32768, 65536])],
                measure_prefix_restore=bool(data.get("measure_prefix_restore", False)),
                run_sanity_gate=bool(data.get("run_sanity_gate", True)),
                power_limits_w=[int(w) for w in data.get("power_limits_w", [])],
            )
    raise FileNotFoundError(f"Benchmark profile {name!r} not found")

def _apply_trial_flags(trial_config: RunConfig, raw_flags: Any) -> None:
    """Apply CLI args, engine_config_overrides, and env overrides from a trial's flags dict."""
    flags: dict[str, Any]
    if isinstance(raw_flags, str):
        try:
            parsed = json.loads(raw_flags)
            flags = parsed if isinstance(parsed, dict) else {}
        except Exception:
            flags = {}
    elif isinstance(raw_flags, dict):
        flags = raw_flags
    else:
        return

    if not flags:
        return

    for key, value in flags.items():
        if key in ("extra_args", "cli_args") and isinstance(value, list):
            trial_config.runtime.extra_args.extend(str(v) for v in value)
        elif key in ("overrides", "engine_config_overrides") and isinstance(value, dict):
            trial_config.runtime.engine_config_overrides.update(value)
        elif key in ("env", "extra_env") and isinstance(value, dict):
            for ek, ev in value.items():
                trial_config.runtime.extra_env[str(ek)] = str(ev)
        elif key == "quality_shortcuts" and isinstance(value, list):
            for sc in value:
                if str(sc) not in trial_config.runtime.quality_shortcuts:
                    trial_config.runtime.quality_shortcuts.append(str(sc))
        elif key.startswith("-"):
            if value is True:
                trial_config.runtime.extra_args.append(key)
            elif value is False or value is None:
                continue
            elif isinstance(value, list):
                for item in value:
                    trial_config.runtime.extra_args.extend([key, str(item)])
            else:
                trial_config.runtime.extra_args.extend([key, str(value)])
        else:
            trial_config.runtime.engine_config_overrides[key] = value

_KNOB_TIER_ORDER: dict[str, int] = {
    "quick": 0,
    "reasonable": 1,
    "exhaustive": 2,
}


def _knob_value_to_flags(knob: Any, value: Any) -> dict[str, Any]:
    """Convert a single manifest TuningKnobSpec + value into a trial flags dict."""
    flags: dict[str, Any] = {}
    applies_to = getattr(knob, "applies_to", None)
    override_key = getattr(knob, "override_key", None)
    env_key = getattr(knob, "env_key", None)
    flag_list = list(getattr(knob, "flag", None) or [])
    flag_true = list(getattr(knob, "flag_true", None) or [])
    flag_false = list(getattr(knob, "flag_false", None) or [])
    shortcut_when_not = list(getattr(knob, "quality_shortcut_when_not", None) or [])

    if applies_to == "runtime.kv_quant":
        flags["kv_quant"] = str(value)
    elif override_key:
        flags["overrides"] = {str(override_key): value}
    elif env_key:
        flags["env"] = {str(env_key): str(value)}
    elif value is True and flag_true:
        flags["extra_args"] = [str(eval_native_template(str(a), {"value": value})) for a in flag_true]
    elif value is False and flag_false:
        flags["extra_args"] = [str(eval_native_template(str(a), {"value": value})) for a in flag_false]
    elif flag_list:
        if isinstance(value, bool):
            if value:
                flags["extra_args"] = [
                    str(eval_native_template(str(a), {"value": value})) for a in flag_list
                ]
        else:
            has_placeholder = any("{{" in str(a) or "{%" in str(a) for a in flag_list)
            args = [str(eval_native_template(str(a), {"value": value})) for a in flag_list]
            if len(args) == 1 and not has_placeholder:
                args.append(str(value))
            flags["extra_args"] = args

    if shortcut_when_not and value not in shortcut_when_not:
        knob_name = str(getattr(knob, "name", "knob"))
        tag = f"kv_quant:{value}" if applies_to == "runtime.kv_quant" else f"{knob_name}:{value}"
        flags["quality_shortcuts"] = [tag]
    return flags


def _merge_flag_dicts(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge two trial flags dicts cleanly without mutating either input."""
    merged: dict[str, Any] = {}
    for key, val in base.items():
        if isinstance(val, dict):
            merged[key] = dict(val)
        elif isinstance(val, list):
            merged[key] = list(val)
        else:
            merged[key] = val
    for key, val in delta.items():
        if key in ("extra_args", "cli_args", "quality_shortcuts") and isinstance(val, list):
            existing = list(merged.get(key) or [])
            if key == "quality_shortcuts":
                for item in val:
                    if item not in existing:
                        existing.append(item)
            else:
                existing.extend(val)
            merged[key] = existing
        elif key in ("overrides", "engine_config_overrides", "env", "extra_env") and isinstance(val, dict):
            existing = dict(merged.get(key) or {})
            existing.update(val)
            merged[key] = existing
        else:
            merged[key] = val
    return merged


def _knob_value_allowed_for_hw(
    knob: Any,
    value: Any,
    hw: HardwareProfile | None,
    config: RunConfig | None,
) -> bool:
    min_sm_map = getattr(knob, "min_sm", None) or {}
    req_sm = min_sm_map.get(str(value))
    if req_sm is None or hw is None or not hw.gpus:
        return True
    target_uuids = {g.gpu_uuid for g in config.placement.gpus} if config and config.placement.gpus else set()
    target_gpus = [g for g in hw.gpus if not target_uuids or g.gpu_uuid in target_uuids]
    if not target_gpus:
        return True
    return all((g.sm_major, g.sm_minor) >= tuple(req_sm) for g in target_gpus)


def _expand_tuning_knob_kv_quants(
    adapter: EngineAdapter | None,
    profile_name: str,
    *,
    hw: HardwareProfile | None = None,
    config: RunConfig | None = None,
) -> list[KvQuant] | None:
    """Return KV quant candidates from any eligible `applies_to: runtime.kv_quant` knob."""
    manifest = getattr(adapter, "manifest", None) if adapter is not None else None
    knobs = list(getattr(manifest, "tuning_knobs", None) or [])
    if not knobs:
        return None
    max_tier = _KNOB_TIER_ORDER.get(profile_name.strip().lower(), 1)
    for knob in knobs:
        if getattr(knob, "applies_to", None) != "runtime.kv_quant":
            continue
        knob_tier = _KNOB_TIER_ORDER.get(str(getattr(knob, "tier", "reasonable")), 1)
        if knob_tier > max_tier:
            continue
        raw_values = list(getattr(knob, "values", None) or [])
        eligible = [v for v in raw_values if _knob_value_allowed_for_hw(knob, v, hw, config)]
        if eligible:
            return [KvQuant(k=str(v), v=str(v)) for v in eligible]
    return None


def _expand_tuning_knob_variants(
    adapter: EngineAdapter | None,
    profile_name: str,
    *,
    hw: HardwareProfile | None = None,
    config: RunConfig | None = None,
) -> list[dict[str, Any]]:
    """Expand manifest.tuning_knobs into default + one-factor-at-a-time flag variants (no duplicate flags)."""
    manifest = getattr(adapter, "manifest", None) if adapter is not None else None
    knobs = list(getattr(manifest, "tuning_knobs", None) or [])
    if not knobs:
        return [{}]

    max_tier = _KNOB_TIER_ORDER.get(profile_name.strip().lower(), 1)
    flag_knobs: list[Any] = []
    default_assignments: dict[str, Any] = {}
    sweepable: list[tuple[Any, list[Any], Any]] = []

    for knob in knobs:
        applies_to = getattr(knob, "applies_to", None)
        if applies_to == "runtime.kv_quant":
            continue
        knob_tier = _KNOB_TIER_ORDER.get(str(getattr(knob, "tier", "reasonable")), 1)
        raw_values = list(getattr(knob, "values", None) or [])
        eligible_values = [v for v in raw_values if _knob_value_allowed_for_hw(knob, v, hw, config)]

        flag_knobs.append(knob)
        default_val = getattr(knob, "default", None)
        if default_val is not None and _knob_value_allowed_for_hw(knob, default_val, hw, config):
            default_assignments[knob.name] = default_val
        if knob_tier <= max_tier and len(eligible_values) > 1:
            sweepable.append((knob, eligible_values, default_val))

    def _materialize(assignments: dict[str, Any]) -> dict[str, Any]:
        combined: dict[str, Any] = {}
        for knob in flag_knobs:
            if knob.name in assignments:
                combined = _merge_flag_dicts(combined, _knob_value_to_flags(knob, assignments[knob.name]))
        return combined

    variants: list[dict[str, Any]] = [_materialize(default_assignments)]
    seen_keys: set[str] = {json.dumps(variants[0], sort_keys=True)}
    for knob, values, default_val in sweepable:
        for val in values:
            if val == default_val:
                continue
            cand = dict(default_assignments)
            cand[knob.name] = val
            mat = _materialize(cand)
            sig = json.dumps(mat, sort_keys=True)
            if sig not in seen_keys:
                seen_keys.add(sig)
                variants.append(mat)
    return variants


_UNQUANTIZED_KV_TYPES = frozenset({"f16", "bf16", "f32", "fp16", "fp32"})


def _is_incompatible_flash_attn_kv(spec: dict[str, Any], engine_component: str) -> str | None:
    """Return a skip reason when a llama.cpp trial disables flash_attn with quantized V cache."""
    if not engine_component.startswith("llama.cpp"):
        return None
    kv_v = str(spec.get("kv_quant_v", "f16")).strip().lower()
    if kv_v in _UNQUANTIZED_KV_TYPES:
        return None
    flags = spec.get("flags") or {}
    extra_args = [str(a) for a in (flags.get("extra_args") or [])]
    fa_off = False
    for idx, arg in enumerate(extra_args):
        low = arg.lower()
        if low in {"--flash-attn=off", "--flash-attn=0", "--flash-attn=false", "-fa=off", "-fa=0"}:
            fa_off = True
            break
        if (
            low in {"--flash-attn", "-fa"}
            and idx + 1 < len(extra_args)
            and extra_args[idx + 1].strip().lower() in {"off", "0", "false"}
        ):
            fa_off = True
            break
    if fa_off:
        return f"Skipped expected_unsupported_variant: quantized V cache ({kv_v}) requires --flash-attn on"
    return None
