"""Canonical strict path segment validation and directory confinement helpers."""

from __future__ import annotations

import re
from pathlib import Path, PureWindowsPath

_SAFE_SEGMENT_DOT_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SAFE_SEGMENT_NO_DOT_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def validate_safe_segment(
    value: str,
    *,
    field_name: str = "value",
    allow_dot_inside: bool = True,
    max_len: int = 128,
) -> str:
    """Validate a single path segment identifier against strict allowlist rules.

    Rejects empty strings, `.`, `..`, leading `.`, `/`, `\\`, NUL (`\\x00`),
    control characters, whitespace-only values, and strings exceeding `max_len`.
    Allows only `^[A-Za-z0-9][A-Za-z0-9._-]*$` (or without `.` when
    `allow_dot_inside=False`).
    """
    if not isinstance(value, str):
        raise ValueError(f"Invalid {field_name}: expected string, got {type(value).__name__}")
    if not value or not value.strip():
        raise ValueError(f"Invalid {field_name}: must not be empty or whitespace")
    if len(value) > max_len:
        raise ValueError(f"Invalid {field_name}: length {len(value)} exceeds max_len={max_len}")
    if "\x00" in value:
        raise ValueError(f"Invalid {field_name}: contains NUL byte")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Invalid {field_name}: contains control character")
    if value in (".", "..") or value.startswith("."):
        raise ValueError(f"Invalid {field_name}: {value!r} must not start with '.' or be '.'/'..'")
    if "/" in value or "\\" in value:
        raise ValueError(f"Invalid {field_name}: {value!r} must not contain path separators")

    pattern = _SAFE_SEGMENT_DOT_RE if allow_dot_inside else _SAFE_SEGMENT_NO_DOT_RE
    if pattern.fullmatch(value) is None:
        raise ValueError(
            f"Invalid {field_name}: {value!r} contains disallowed characters"
        )
    return value


def safe_resolve_under(
    base_dir: Path,
    *rel_parts: str,
    allow_self: bool = False,
) -> Path:
    """Resolve `rel_parts` strictly under `base_dir` and guard against traversal/symlink escapes.

    Raises `ValueError` if any part is empty (unless no parts and `allow_self=True`),
    contains NUL, is absolute, contains `..` segments before resolution, or if the
    resolved target escapes `base_dir` (or equals `base_dir` when `allow_self=False`).
    """
    base_resolved = base_dir.resolve()

    if not rel_parts:
        if allow_self:
            return base_resolved
        raise ValueError(f"Path must resolve strictly beneath {base_resolved}, got empty relative path")

    cleaned_parts: list[str] = []
    for part in rel_parts:
        if not isinstance(part, str) or not part:
            raise ValueError("Relative path part must be a non-empty string")
        if "\x00" in part:
            raise ValueError(f"Relative path part contains NUL byte: {part!r}")
        if part.startswith("/") or part.startswith("\\") or Path(part).is_absolute() or PureWindowsPath(part).is_absolute():
            raise ValueError(f"Absolute path part is not allowed: {part!r}")
        if ".." in Path(part).parts or ".." in PureWindowsPath(part).parts:
            raise ValueError(f"Path traversal segment '..' is not allowed: {part!r}")
        cleaned_parts.append(part)

    resolved = base_resolved.joinpath(*cleaned_parts).resolve()
    if not resolved.is_relative_to(base_resolved):
        raise ValueError(f"Resolved path {resolved} escapes base directory {base_resolved}")
    if not allow_self and resolved == base_resolved:
        raise ValueError(f"Resolved path must be strictly beneath {base_resolved}, not equal to it")
    return resolved
