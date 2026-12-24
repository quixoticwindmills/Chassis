"""Helper to construct valid minimal GGUF v3 binary files for deterministic tests."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from chassis.library.artifacts import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
)


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_synthetic_gguf(path: Path, metadata: dict[str, Any], *, version: int = 3) -> Path:
    """Write a minimal valid GGUF binary header with the given metadata KV entries."""
    chunks: list[bytes] = [
        GGUF_MAGIC,
        struct.pack("<IQQ", version, 0, len(metadata)),
    ]
    for key, value in metadata.items():
        chunks.append(_pack_string(key))
        if isinstance(value, bool):
            chunks.append(struct.pack("<I?", GGUF_TYPE_BOOL, value))
        elif isinstance(value, int):
            chunks.append(struct.pack("<II", GGUF_TYPE_UINT32, value))
        elif isinstance(value, float):
            chunks.append(struct.pack("<If", GGUF_TYPE_FLOAT32, value))
        elif isinstance(value, str):
            chunks.append(struct.pack("<I", GGUF_TYPE_STRING))
            chunks.append(_pack_string(value))
        elif isinstance(value, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            chunks.append(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(value)))
            for v in value:
                chunks.append(struct.pack("<I", v))
        else:
            raise TypeError(f"Unsupported test GGUF metadata type for {key}: {type(value)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(chunks))
    return path
