"""Model artifact header parsing (GGUF v2/v3) and SHA-256 indexing."""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from chassis.core.models import ModelArtifact

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs (spec v2/v3)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# Common llama.cpp general.file_type enum mappings
_GGUF_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

_QUANT_FILENAME_RE = re.compile(
    r"(?:^|[-_.])((?:I?Q[1-8]_[01KMNSX_]+|BF16|F16|F32|FP8|NVFP4|MXFP4|TQ[12]_0))(?:[-_.]|$)",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


class GgufParseError(ValueError):
    """Raised when a file does not have a valid GGUF v2/v3 header."""


@dataclass
class GgufHeaderInfo:
    version: int
    tensor_count: int
    arch: str | None = None
    name: str | None = None
    quant: str | None = None
    n_layer: int | None = None
    n_head: int | None = None
    n_head_kv: int | None = None
    head_dim: int | None = None
    embedding_length: int | None = None
    n_ctx_train: int | None = None
    n_expert: int | None = None
    n_expert_used: int | None = None
    has_chat_template: bool = False
    raw_kv: dict[str, Any] = field(default_factory=dict)


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GgufParseError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes)")
    return data


def _read_string(fh: BinaryIO, max_len: int = 1_048_576) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > max_len:
        # Skip huge strings (e.g. giant vocab payloads) without loading into memory
        fh.seek(length, 1)
        return f"<skipped:{length}B>"
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(fh: BinaryIO, val_type: int, *, capture_arrays: bool = False) -> Any:
    if val_type in _SCALAR_STRUCTS:
        fmt = _SCALAR_STRUCTS[val_type]
        return struct.unpack(fmt, _read_exact(fh, struct.calcsize(fmt)))[0]
    if val_type == GGUF_TYPE_STRING:
        return _read_string(fh)
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_STRUCTS:
            elem_size = struct.calcsize(_SCALAR_STRUCTS[elem_type])
            if not capture_arrays or count > 64:
                fh.seek(elem_size * count, 1)
                return f"<array:{count}>"
            return [
                struct.unpack(_SCALAR_STRUCTS[elem_type], _read_exact(fh, elem_size))[0]
                for _ in range(count)
            ]
        if elem_type == GGUF_TYPE_STRING:
            if not capture_arrays or count > 64:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    fh.seek(slen, 1)
                return f"<string_array:{count}>"
            return [_read_string(fh) for _ in range(count)]
        # Nested arrays (rare)
        items = [_read_value(fh, elem_type, capture_arrays=False) for _ in range(count)]
        return items if capture_arrays else f"<array:{count}>"
    raise GgufParseError(f"Unknown GGUF metadata value type: {val_type}")


def parse_gguf_header(path: Path) -> GgufHeaderInfo:
    """Parse GGUF v2/v3 header metadata without reading tensor payloads."""
    with path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GgufParseError(f"Invalid GGUF magic {magic!r} in {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise GgufParseError(f"Unsupported GGUF version {version} in {path}")

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fh, max_len=4096)
            (val_type,) = struct.unpack("<I", _read_exact(fh, 4))
            # Skip large tokenizer arrays quickly while keeping small useful keys
            capture = not key.startswith("tokenizer.ggml.")
            value = _read_value(fh, val_type, capture_arrays=capture)
            if capture or key == "tokenizer.chat_template":
                kv[key] = value

    arch = str(kv["general.architecture"]) if "general.architecture" in kv else None
    name = str(kv["general.name"]) if "general.name" in kv else path.stem

    file_type = kv.get("general.file_type")
    quant: str | None = None
    if isinstance(file_type, int) and file_type in _GGUF_FILE_TYPES:
        quant = _GGUF_FILE_TYPES[file_type]
    else:
        m = _QUANT_FILENAME_RE.search(path.name)
        if m:
            quant = m.group(1).upper()

    def _arch_int(suffix: str) -> int | None:
        if not arch:
            return None
        val = kv.get(f"{arch}.{suffix}")
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return int(max(val))
        return None

    n_layer = _arch_int("block_count")
    n_head = _arch_int("attention.head_count")
    n_head_kv = _arch_int("attention.head_count_kv") or n_head
    embedding_length = _arch_int("embedding_length")
    n_ctx_train = _arch_int("context_length")
    n_expert = _arch_int("expert_count")
    n_expert_used = _arch_int("expert_used_count")

    key_len = _arch_int("attention.key_length")
    val_len = _arch_int("attention.value_length")
    if key_len is not None and val_len is not None:
        head_dim: int | None = max(key_len, val_len)
    elif key_len is not None:
        head_dim = key_len
    elif embedding_length is not None and n_head:
        head_dim = embedding_length // n_head
    else:
        head_dim = None

    return GgufHeaderInfo(
        version=version,
        tensor_count=tensor_count,
        arch=arch,
        name=name,
        quant=quant,
        n_layer=n_layer,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        embedding_length=embedding_length,
        n_ctx_train=n_ctx_train,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        has_chat_template="tokenizer.chat_template" in kv,
        raw_kv=kv,
    )


def compute_file_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_gguf_shards(path: Path) -> list[Path]:
    """Return all shard files if `path` is part of a split GGUF set, else `[path]`."""
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, _idx, total_str = m.groups()
    total = int(total_str)
    shards: list[Path] = []
    for i in range(1, total + 1):
        candidate = path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if candidate.exists():
            shards.append(candidate)
    return shards or [path]


def inspect_gguf_artifact(
    path: Path,
    *,
    root_id: str | None = None,
    compute_sha256: bool = True,
) -> ModelArtifact:
    """Parse a GGUF model file (or first shard) into a canonical ModelArtifact."""
    resolved = path.resolve()
    header = parse_gguf_header(resolved)
    shards = find_gguf_shards(resolved)
    total_size = sum(p.stat().st_size for p in shards)

    if compute_sha256:
        sha256 = compute_file_sha256(resolved)
    else:
        # Fast deterministic fingerprint when caller defers full hashing
        sha256 = hashlib.sha256(f"{resolved}:{total_size}".encode()).hexdigest()

    return ModelArtifact(
        artifact_id=f"sha256:{sha256[:16]}",
        name=header.name or resolved.stem,
        path=str(resolved),
        root_id=root_id,
        format="gguf",
        size_bytes=total_size,
        sha256=sha256,
        arch=header.arch,
        quant=header.quant,
        n_layer=header.n_layer,
        n_head_kv=header.n_head_kv,
        head_dim=header.head_dim,
        n_ctx_train=header.n_ctx_train,
        n_expert=header.n_expert,
        n_expert_used=header.n_expert_used,
        metadata={
            "gguf_version": header.version,
            "tensor_count": header.tensor_count,
            "has_chat_template": header.has_chat_template,
            "shard_count": len(shards),
            "shards": [str(p) for p in shards],
        },
    )
