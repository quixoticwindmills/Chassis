"""Pure binary GGUF header parser and shard discovery utilities."""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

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

_GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    # ik_llama.cpp custom tensor type IDs
    133: "IQ4_K",
    134: "IQ3_K",
    135: "IQ2_K",
    136: "IQ5_K",
    137: "IQ6_K",
    138: "IQ2_K_R4",
    139: "IQ4_KS_R4",
    140: "IQ3_KS",
    141: "IQ2_KS",
    142: "IQ1_KT",
}

_IK_LLAMA_ONLY_TYPES: frozenset[str] = frozenset(
    {"IQ4_KS_R4", "IQ2_K_R4", "IQ3_KS", "IQ2_KS", "IQ1_KT", "IQ4_K", "IQ3_K", "IQ2_K", "IQ5_K", "IQ6_K"}
)

_QUANT_BPW: dict[str, float] = {
    "F64": 64.0,
    "F32": 32.0,
    "F16": 16.0,
    "FP16": 16.0,
    "BF16": 16.0,
    "Q8_0": 8.5,
    "Q8_1": 9.0,
    "Q8_K": 8.5,
    "FP8": 8.0,
    "Q6_K": 6.56,
    "IQ6_K": 6.5,
    "Q5_1": 6.0,
    "Q5_K_M": 5.69,
    "Q5_K_S": 5.54,
    "Q5_K": 5.5,
    "Q5_0": 5.5,
    "IQ5_K": 5.5,
    "Q4_1": 5.0,
    "Q4_K_M": 4.85,
    "Q4_K_L": 5.0,
    "Q4_K_S": 4.58,
    "Q4_K_XL": 5.0,
    "Q4_K": 4.5,
    "Q4_0": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "IQ4_K": 4.5,
    "IQ4_KS_R4": 4.2,
    "MXFP4": 4.25,
    "NVFP4": 4.25,
    "AWQ": 4.0,
    "GPTQ": 4.0,
    "MARLIN": 4.0,
    "EXL3": 4.5,
    "COMPRESSED_TENSORS": 4.5,
    "Q3_K_L": 3.89,
    "Q3_K_M": 3.44,
    "Q3_K_S": 3.06,
    "Q3_K": 3.4,
    "IQ3_M": 3.7,
    "IQ3_S": 3.44,
    "IQ3_XS": 3.3,
    "IQ3_XXS": 3.06,
    "IQ3_KS": 3.2,
    "IQ3_K": 3.4,
    "Q2_K": 2.56,
    "Q2_K_S": 2.4,
    "IQ2_M": 2.7,
    "IQ2_S": 2.5,
    "IQ2_XS": 2.31,
    "IQ2_XXS": 2.06,
    "IQ2_KS": 2.2,
    "IQ2_K": 2.4,
    "IQ2_K_R4": 2.3,
    "TQ2_0": 2.06,
    "IQ1_M": 1.75,
    "TQ1_0": 1.69,
    "IQ1_S": 1.56,
    "IQ1_KT": 1.5,
}

_HF_QUANT_METHOD_MAP: dict[str, str] = {
    "awq": "AWQ",
    "gptq": "GPTQ",
    "fp8": "FP8",
    "compressed-tensors": "COMPRESSED_TENSORS",
    "modelopt": "NVFP4",
    "nvfp4": "NVFP4",
    "mxfp4": "MXFP4",
    "bitsandbytes": "BITSANDBYTES",
    "exl3": "EXL3",
    "marlin": "MARLIN",
}

_HF_DTYPE_MAP: dict[str, str] = {
    "bfloat16": "BF16",
    "float16": "FP16",
    "float32": "F32",
    "float8_e4m3fn": "FP8",
    "float8_e5m2": "FP8",
    "fp8": "FP8",
}

_ARCH_EFFECTIVE_KV_RATIO: dict[str, float] = {
    "muse-glimmer": 0.25,
}

_DEFAULT_FILE_EXTENSIONS: dict[str, str] = {
    ".gguf": "gguf",
    ".basalt": "basalt",
    ".ninfer": "ninfer",
    ".strata": "strata",
}

_QUANT_FILENAME_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:I?Q[1-8]_[01KLMNSX_]+|BF16|F16|F32|FP8|NVFP4|MXFP4|EXL3|TQ[12]_0))(?:[-_.]|$)",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _lookup_quant_bpw(scheme: str | None) -> float | None:
    if not scheme:
        return None
    norm = scheme.strip().upper()
    if norm in _QUANT_BPW:
        return _QUANT_BPW[norm]
    if norm.startswith("UD-"):
        stripped = norm[3:]
        if stripped in _QUANT_BPW:
            return _QUANT_BPW[stripped]
    return None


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
    attention_layer_count: int | None = None
    sliding_window: int | None = None
    has_chat_template: bool = False
    general_type: str | None = None
    ggml_type_ids: set[int] = field(default_factory=set)
    raw_kv: dict[str, Any] = field(default_factory=dict)


_MAX_GGUF_KV_COUNT = 100_000
_MAX_GGUF_TENSOR_COUNT = 500_000
_MAX_GGUF_STRING_LEN = 16 * 1024 * 1024
_MAX_GGUF_ARRAY_COUNT = 2_000_000
_MAX_GGUF_NESTING_DEPTH = 4


def _skip_exact(fh: BinaryIO, n: int, file_size: int | None = None) -> None:
    if n < 0:
        raise GgufParseError(f"Negative skip length {n} in GGUF header")
    if file_size is not None:
        pos = fh.tell()
        if pos + n > file_size:
            raise GgufParseError(
                f"Unexpected EOF while skipping GGUF field (wanted {n} bytes at offset {pos}, file size {file_size})"
            )
    fh.seek(n, 1)


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise GgufParseError(f"Negative read length {n} in GGUF header")
    data = fh.read(n)
    if len(data) != n:
        raise GgufParseError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes)")
    return data


def _read_string(
    fh: BinaryIO,
    max_len: int = 1_048_576,
    *,
    file_size: int | None = None,
) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > _MAX_GGUF_STRING_LEN:
        raise GgufParseError(f"GGUF string length {length} exceeds maximum bound ({_MAX_GGUF_STRING_LEN})")
    if file_size is not None and fh.tell() + length > file_size:
        raise GgufParseError(
            f"GGUF string length {length} exceeds file size ({file_size} bytes)"
        )
    if length > max_len:
        _skip_exact(fh, length, file_size)
        return f"<skipped:{length}B>"
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(
    fh: BinaryIO,
    val_type: int,
    *,
    capture_arrays: bool = False,
    file_size: int | None = None,
    depth: int = 0,
) -> Any:
    if depth > _MAX_GGUF_NESTING_DEPTH:
        raise GgufParseError(f"GGUF array nesting depth exceeded {_MAX_GGUF_NESTING_DEPTH}")
    if val_type in _SCALAR_STRUCTS:
        fmt = _SCALAR_STRUCTS[val_type]
        return struct.unpack(fmt, _read_exact(fh, struct.calcsize(fmt)))[0]
    if val_type == GGUF_TYPE_STRING:
        return _read_string(fh, file_size=file_size)
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > _MAX_GGUF_ARRAY_COUNT:
            raise GgufParseError(f"GGUF array count {count} exceeds maximum bound ({_MAX_GGUF_ARRAY_COUNT})")
        if elem_type in _SCALAR_STRUCTS:
            elem_size = struct.calcsize(_SCALAR_STRUCTS[elem_type])
            byte_len = elem_size * count
            if file_size is not None and fh.tell() + byte_len > file_size:
                raise GgufParseError(
                    f"GGUF array of {count} scalars ({byte_len} bytes) exceeds file size ({file_size})"
                )
            if not capture_arrays or count > 256:
                _skip_exact(fh, byte_len, file_size)
                return f"<array:{count}>"
            return [
                struct.unpack(_SCALAR_STRUCTS[elem_type], _read_exact(fh, elem_size))[0]
                for _ in range(count)
            ]
        if elem_type == GGUF_TYPE_STRING:
            if not capture_arrays or count > 64:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    if slen > _MAX_GGUF_STRING_LEN:
                        raise GgufParseError(
                            f"GGUF string array element length {slen} exceeds maximum bound ({_MAX_GGUF_STRING_LEN})"
                        )
                    _skip_exact(fh, slen, file_size)
                return f"<string_array:{count}>"
            return [_read_string(fh, file_size=file_size) for _ in range(count)]
        if elem_type != GGUF_TYPE_ARRAY:
            raise GgufParseError(f"Unknown GGUF array element type: {elem_type}")
        items = [
            _read_value(fh, elem_type, capture_arrays=False, file_size=file_size, depth=depth + 1)
            for _ in range(count)
        ]
        return items if capture_arrays else f"<array:{count}>"
    raise GgufParseError(f"Unknown GGUF metadata value type: {val_type}")


def parse_gguf_header(path: Path) -> GgufHeaderInfo:
    """Parse GGUF v2/v3 header metadata without reading tensor payloads."""
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GgufParseError(f"Invalid GGUF magic {magic!r} in {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise GgufParseError(f"Unsupported GGUF version {version} in {path}")
        if kv_count > _MAX_GGUF_KV_COUNT:
            raise GgufParseError(f"GGUF kv_count={kv_count} exceeds maximum bound in {path}")
        if tensor_count > _MAX_GGUF_TENSOR_COUNT:
            raise GgufParseError(f"GGUF tensor_count={tensor_count} exceeds maximum bound in {path}")

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fh, max_len=4096, file_size=file_size)
            (val_type,) = struct.unpack("<I", _read_exact(fh, 4))
            capture = not key.startswith("tokenizer.ggml.")
            value = _read_value(fh, val_type, capture_arrays=capture, file_size=file_size)
            if capture or key == "tokenizer.chat_template":
                kv[key] = value

        # Parse tensor info table immediately after KV metadata (header-only; zero weight bytes read)
        ggml_type_ids: set[int] = set()
        for _ in range(tensor_count):
            _read_string(fh, max_len=4096, file_size=file_size)  # tensor name
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims > 16:
                raise GgufParseError(f"Invalid tensor n_dims={n_dims} in {path}")
            if n_dims:
                _skip_exact(fh, 8 * n_dims, file_size)  # skip uint64 dims[n_dims]
            ggml_type, _offset = struct.unpack("<IQ", _read_exact(fh, 12))
            ggml_type_ids.add(ggml_type)

    arch = str(kv["general.architecture"]) if "general.architecture" in kv else None
    name = str(kv["general.name"]) if "general.name" in kv else path.stem
    general_type = str(kv["general.type"]) if "general.type" in kv else None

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
    sliding_window = _arch_int("attention.sliding_window")

    # Hybrid linear-attention / SWA models (e.g. nemochonk, nemotron_h_moe) store per-layer head_count_kv
    # where linear/recurrent layers have 0 KV heads; count positive entries for accurate KV sizing.
    attention_layer_count: int | None = None
    if arch:
        raw_hkv = kv.get(f"{arch}.attention.head_count_kv")
        if isinstance(raw_hkv, list) and raw_hkv and all(isinstance(v, int) for v in raw_hkv):
            pos = sum(1 for v in raw_hkv if v > 0)
            if 0 < pos < len(raw_hkv):
                attention_layer_count = pos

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
        attention_layer_count=attention_layer_count,
        sliding_window=sliding_window,
        has_chat_template="tokenizer.chat_template" in kv,
        general_type=general_type,
        ggml_type_ids=ggml_type_ids,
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

