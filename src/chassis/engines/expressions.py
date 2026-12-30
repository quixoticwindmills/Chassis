"""Sandboxed native-typed expression evaluator (never raw eval())."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jinja2
import jinja2.meta
import jinja2.nodes
from jinja2.nativetypes import NativeCodeGenerator, NativeTemplate
from jinja2.sandbox import ImmutableSandboxedEnvironment

from chassis.engines.manifest import EngineManifest


def _is_absent(val: Any) -> bool:
    return val is None or isinstance(val, jinja2.Undefined)


def _filter_opt_int(val: Any) -> int | None:
    if _is_absent(val) or val == "":
        return None
    return int(val)


def _filter_opt_float(val: Any) -> float | None:
    if _is_absent(val) or val == "":
        return None
    return float(val)


def _filter_opt_str(val: Any) -> str | None:
    if _is_absent(val):
        return None
    return str(val)


def _filter_int_or_default(val: Any, default_val: int = 4096) -> int | None:
    if _is_absent(val) or val is False:
        return None
    if isinstance(val, bool):
        return int(default_val)
    if isinstance(val, int):
        return val
    try:
        return int(val)
    except (TypeError, ValueError):
        return int(default_val) if val else None


def _filter_in_set(val: Any, allowed: list[Any] | tuple[Any, ...] | set[Any]) -> Any:
    if _is_absent(val):
        return None
    return val if val in allowed else None


def _filter_round_down_256(val: Any) -> int:
    if _is_absent(val):
        return 256
    return max(256, (int(val) // 256) * 256)


def _filter_path_parent(val: Any) -> str | None:
    if _is_absent(val) or not val:
        return None
    return str(Path(str(val)).resolve().parent)


def _filter_path_name(val: Any) -> str | None:
    if _is_absent(val) or not val:
        return None
    return Path(str(val)).resolve().name


def _filter_default_none_safe(val: Any, default_value: Any = None, boolean: bool = False) -> Any:
    """Treat Undefined and None as absent without clobbering 0 or False (unless boolean=True)."""
    if _is_absent(val):
        return default_value
    if boolean and not val:
        return default_value
    return val


class _SandboxedNativeEnvironment(ImmutableSandboxedEnvironment):
    """Jinja2 ImmutableSandboxedEnvironment returning native Python/JSON types."""

    code_generator_class = NativeCodeGenerator
    template_class = NativeTemplate


_ALLOWED_FILTERS: dict[str, Any] = {
    "int": lambda v: int(v),
    "float": lambda v: float(v),
    "str": lambda v: str(v),
    "string": lambda v: str(v),
    "bool": lambda v: bool(v),
    "lower": lambda v: str(v).lower() if not _is_absent(v) else "",
    "upper": lambda v: str(v).upper() if not _is_absent(v) else "",
    "default": _filter_default_none_safe,
    "d": _filter_default_none_safe,
    "opt_int": _filter_opt_int,
    "int_or_none": _filter_opt_int,
    "opt_float": _filter_opt_float,
    "float_or_none": _filter_opt_float,
    "opt_str": _filter_opt_str,
    "str_or_none": _filter_opt_str,
    "int_or_default": _filter_int_or_default,
    "in_set": _filter_in_set,
    "round_down_256": _filter_round_down_256,
    "path_parent": _filter_path_parent,
    "path_name": _filter_path_name,
    "length": lambda v: 0 if _is_absent(v) else len(v),
    "join": lambda v, sep=",": "" if _is_absent(v) else sep.join(str(x) for x in v),
}

_ALLOWED_CONTEXT_ROOTS: frozenset[str] = frozenset(
    {
        "config",
        "artifact",
        "placement",
        "sampler",
        "overrides",
        "kv",
        "offload",
        "reasoning",
        "port",
        "hw",
        "config_file",
        "lora",
        "loras",
        "template",
        "mmproj",
        "drafter",
        "gpu_ordinals_csv",
        "null",
        "true",
        "false",
        "none",
        "value",
    }
)


def _create_sandbox_env() -> _SandboxedNativeEnvironment:
    env = _SandboxedNativeEnvironment(undefined=jinja2.ChainableUndefined)
    env.filters = dict(_ALLOWED_FILTERS)
    return env


_SANDBOX_ENV = _create_sandbox_env()


def eval_native_template(expr_or_val: Any, context: dict[str, Any]) -> Any:
    """Evaluate a string template in the sandboxed native environment, preserving native types."""
    if not isinstance(expr_or_val, str):
        return expr_or_val
    if "{{" not in expr_or_val and "{%" not in expr_or_val:
        return expr_or_val
    tmpl = _SANDBOX_ENV.from_string(expr_or_val)
    result = tmpl.render(context)
    if isinstance(result, jinja2.Undefined):
        return None
    return result


def eval_condition(expr: str | None, context: dict[str, Any]) -> bool:
    """Evaluate a boolean `when:` guard expression in the sandboxed environment."""
    if not expr:
        return True
    # Use `({expr}) | bool` so we don't need a global `bool` callable
    wrapped = expr if "{{" in expr else f"{{{{ ({expr}) | bool }}}}"
    result = eval_native_template(wrapped, context)
    return bool(result)


def validate_manifest_expressions(manifest: EngineManifest) -> list[str]:
    """Statically validate syntax, filter allowlist, and context roots for all manifest expressions."""
    errors: list[str] = []

    def _check_template(label: str, raw: str, *, as_condition: bool = False) -> None:
        if not isinstance(raw, str):
            return
        src = raw
        if as_condition:
            src = raw if "{{" in raw else f"{{{{ ({raw}) | bool }}}}"
        elif "{{" not in raw and "{%" not in raw:
            return
        try:
            ast = _SANDBOX_ENV.parse(src)
        except jinja2.TemplateSyntaxError as exc:
            errors.append(f"{label}: syntax error in {raw!r}: {exc}")
            return

        for node in ast.find_all(jinja2.nodes.Filter):
            if node.name not in _ALLOWED_FILTERS:
                errors.append(f"{label}: disallowed filter {node.name!r} in {raw!r}")

        try:
            undeclared = jinja2.meta.find_undeclared_variables(ast)
        except jinja2.TemplateError as exc:
            errors.append(f"{label}: template check error in {raw!r}: {exc}")
            return

        bad_roots = sorted(v for v in undeclared if v not in _ALLOWED_CONTEXT_ROOTS)
        if bad_roots:
            errors.append(f"{label}: disallowed context root(s) {bad_roots} in {raw!r}")

    def _walk_template_obj(label: str, obj: Any) -> None:
        if isinstance(obj, str):
            _check_template(label, obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk_template_obj(f"{label}.{k}", v)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk_template_obj(f"{label}[{idx}]", item)

    if manifest.serving.upstream_model_name:
        _check_template("serving.upstream_model_name", manifest.serving.upstream_model_name)

    for idx, arg in enumerate(manifest.launch.base_args):
        _check_template(f"launch.base_args[{idx}]", arg)

    for key, rule in manifest.launch.flag_map.items():
        if isinstance(rule, list):
            for idx, arg in enumerate(rule):
                _check_template(f"launch.flag_map.{key}[{idx}]", arg)
        else:
            if rule.when:
                _check_template(f"launch.flag_map.{key}.when", rule.when, as_condition=True)
            for idx, arg in enumerate(rule.args):
                _check_template(f"launch.flag_map.{key}.args[{idx}]", arg)
            if rule.item:
                _check_template(f"launch.flag_map.{key}.item", rule.item)

    for key, orule in manifest.launch.override_map.items():
        if orule.when:
            _check_template(f"launch.override_map.{key}.when", orule.when, as_condition=True)

    for k, v in manifest.launch.env.items():
        _check_template(f"launch.env.{k}", v)

    if manifest.launch.config_file is not None:
        _walk_template_obj("launch.config_file.template", manifest.launch.config_file.template)

    for acc in manifest.accepts:
        for cname, crule in acc.companions.items():
            if crule.when:
                _check_template(f"accepts[{acc.format}].companions.{cname}.when", crule.when, as_condition=True)

    for qrule in manifest.quality_shortcut_rules:
        _check_template(f"quality_shortcut_rules[{qrule.id}].tag", qrule.tag)

    return errors
