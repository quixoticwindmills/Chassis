"""CLI flag, schema, and `llama-swap -validate` contract differ for staged upstream candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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

    req = required_flags or set()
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


def validate_candidate_router_config(
    *,
    candidate_router_bin: Path,
    compiled_yaml_path: Path,
) -> RouterSchemaDiffReport:
    """Run staged `llama-swap -config <tmp_yaml> -validate` to catch schema breaks before promotion."""
    validator = make_llama_swap_validator(candidate_router_bin)
    ok, output = validator(compiled_yaml_path)
    return RouterSchemaDiffReport(validate_passed=ok, output=output)
