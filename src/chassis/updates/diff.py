"""CLI flag, schema, and `llama-swap -validate` contract differ for staged upstream candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chassis.engines.base import EngineAdapter
from chassis.router.compiler import make_llama_swap_validator


@dataclass
class FlagDiffReport:
    active_flag_count: int
    candidate_flag_count: int
    added_flags: list[str] = field(default_factory=list)
    removed_flags: list[str] = field(default_factory=list)
    breaking_removed_flags: list[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class RouterSchemaDiffReport:
    validate_passed: bool
    output: str


def _extract_flag_token(arg: str) -> str | None:
    if not isinstance(arg, str):
        return None
    token = arg.strip()
    if not token.startswith("-") or token in {"-", "--"}:
        return None
    return token.split("=", 1)[0]


def _derive_required_flags(adapter: EngineAdapter) -> set[str]:
    """Derive required CLI flags from manifest diagnostics + static launch args/flag rules."""
    manifest = getattr(adapter, "manifest", None)
    if manifest is None:
        return set()

    req: set[str] = set()
    diagnostics = getattr(manifest, "diagnostics", None)
    if diagnostics is not None:
        for flag in getattr(diagnostics, "required_help_flags", ()):
            tok = _extract_flag_token(flag)
            if tok:
                req.add(tok)

    launch = getattr(manifest, "launch", None)
    if launch is not None:
        for arg in getattr(launch, "base_args", ()):
            tok = _extract_flag_token(arg)
            if tok:
                req.add(tok)
        flag_map = getattr(launch, "flag_map", {}) or {}
        for rule in flag_map.values():
            if isinstance(rule, list):
                for arg in rule:
                    tok = _extract_flag_token(arg)
                    if tok:
                        req.add(tok)
            else:
                rule_flag = getattr(rule, "flag", None)
                tok = _extract_flag_token(rule_flag) if rule_flag else None
                if tok:
                    req.add(tok)
                for arg in getattr(rule, "args", ()):
                    tok = _extract_flag_token(arg)
                    if tok:
                        req.add(tok)
    return req


def diff_engine_flags(
    *,
    adapter: EngineAdapter,
    active_binary: Path | None,
    candidate_binary: Path,
    required_flags: set[str] | None = None,
) -> FlagDiffReport:
    """Compare `--help` CLI flags between active and staged candidate engine binaries."""
    active_flags = adapter.list_supported_flags(active_binary) if active_binary else set()
    candidate_flags = adapter.list_supported_flags(candidate_binary)

    added = sorted(candidate_flags - active_flags)
    removed = sorted(active_flags - candidate_flags) if active_flags else []

    req = required_flags if required_flags is not None else _derive_required_flags(adapter)
    breaking = sorted(
        flag for flag in req if candidate_flags and flag not in candidate_flags
    )
    if active_flags:
        # Also catch flags that were both required and explicitly removed
        breaking = sorted(set(breaking) | (set(removed) & req))

    return FlagDiffReport(
        active_flag_count=len(active_flags),
        candidate_flag_count=len(candidate_flags),
        added_flags=added,
        removed_flags=removed,
        breaking_removed_flags=breaking,
        passed=len(breaking) == 0,
    )


def _flatten_schema_types(obj: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, val in obj.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            if not val:
                flat[dotted] = "dict"
            else:
                flat.update(_flatten_schema_types(val, dotted))
        elif isinstance(val, bool):
            flat[dotted] = "bool"
        else:
            flat[dotted] = type(val).__name__
    return flat


def diff_config_schema(old_cfg: dict[str, Any], new_cfg: dict[str, Any]) -> dict[str, Any]:
    """Diff JSON/TOML configuration schemas by dotted key paths (added, removed, type-changed)."""
    old_flat = _flatten_schema_types(old_cfg)
    new_flat = _flatten_schema_types(new_cfg)

    old_keys = set(old_flat)
    new_keys = set(new_flat)
    added = sorted(new_keys - old_keys)
    removed = sorted(old_keys - new_keys)
    type_changed = [
        {"key": k, "old_type": old_flat[k], "new_type": new_flat[k]}
        for k in sorted(old_keys & new_keys)
        if old_flat[k] != new_flat[k]
    ]
    return {
        "added_keys": added,
        "removed_keys": removed,
        "type_changed_keys": type_changed,
        "passed": len(removed) == 0 and len(type_changed) == 0,
    }


def validate_candidate_router_config(
    *,
    candidate_router_bin: Path,
    compiled_yaml_path: Path,
) -> RouterSchemaDiffReport:
    """Run staged `llama-swap -config <tmp_yaml> -validate` to catch schema breaks before promotion."""
    validator = make_llama_swap_validator(candidate_router_bin)
    ok, output = validator(compiled_yaml_path)
    return RouterSchemaDiffReport(validate_passed=ok, output=output)
