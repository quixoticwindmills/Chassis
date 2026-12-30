"""Structured config file rendering (JSON / TOML / YAML)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import yaml

from chassis.engines.expressions import eval_native_template


def _render_template_tree(node: Any, context: dict[str, Any], *, omit_nulls: bool) -> Any:
    if isinstance(node, str):
        return eval_native_template(node, context)
    if isinstance(node, list):
        rendered_list = [_render_template_tree(item, context, omit_nulls=omit_nulls) for item in node]
        if omit_nulls:
            rendered_list = [x for x in rendered_list if x is not None]
        return rendered_list
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        merge_val: Any = None
        for k, v in node.items():
            if k == "$merge":
                merge_val = eval_native_template(v, context)
                continue
            rendered = _render_template_tree(v, context, omit_nulls=omit_nulls)
            if omit_nulls and rendered is None:
                continue
            if omit_nulls and isinstance(rendered, dict) and not rendered:
                continue
            out[k] = rendered
        if isinstance(merge_val, dict):
            for mk, mv in merge_val.items():
                if omit_nulls and mv is None:
                    continue
                out[mk] = mv
        return out
    return node


def _toml_escape_string(value: str) -> str:
    out: list[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _toml_format_key(key: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return f'"{_toml_escape_string(key)}"'


def _toml_val(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_val(v) for v in value) + "]"
    return f'"{_toml_escape_string(str(value))}"'


def _serialize_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []

    def _emit_table(table: dict[str, Any], prefix: list[str]) -> None:
        scalars = [(k, v) for k, v in table.items() if not isinstance(v, dict) and v is not None]
        subtables = [(k, v) for k, v in table.items() if isinstance(v, dict) and v]
        if prefix and scalars:
            header = ".".join(_toml_format_key(p) for p in prefix)
            lines.append(f"[{header}]")
            for k, v in scalars:
                lines.append(f"{_toml_format_key(k)} = {_toml_val(v)}")
            lines.append("")
        elif not prefix and scalars:
            for k, v in scalars:
                lines.append(f"{_toml_format_key(k)} = {_toml_val(v)}")
            lines.append("")
        for k, sub in subtables:
            _emit_table(sub, [*prefix, k])

    _emit_table(data, [])
    return "\n".join(lines).rstrip() + "\n"


def render_config_file(
    fmt: Literal["json", "toml", "yaml"],
    template: dict[str, Any],
    context: dict[str, Any],
    *,
    omit_nulls: bool = True,
) -> str:
    rendered = _render_template_tree(template, context, omit_nulls=omit_nulls)
    if not isinstance(rendered, dict):
        rendered = {}
    if fmt == "json":
        return json.dumps(rendered, indent=2) + "\n"
    if fmt == "toml":
        return _serialize_toml(rendered)
    return yaml.safe_dump(rendered, sort_keys=False)
