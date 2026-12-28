"""Model artifact header parsing (GGUF, Basalt, NInfer, Strata, EXL3, safetensors) and zero-copy root scanner."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from chassis.core.config_store import ConfigStore, atomic_write_json, read_json
from chassis.core.models import ArtifactFormat, ModelArtifact
from chassis.core.workspace import Workspace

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


def slugify_family_name(name: str) -> str:
    """Convert a human-readable model family name to a stable lowercase slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "model-family"


def infer_family_name(artifact: ModelArtifact) -> str:
    """Derive a clean human-readable ModelFamily name from artifact metadata, arch, or filename."""
    base = artifact.metadata.get("base_model") or artifact.metadata.get("general.name")
    raw_name = base.strip().split("/")[-1] if isinstance(base, str) and base.strip() else artifact.name

    # Strip file extensions, shard suffixes, and trailing quantization tags (including Unsloth UD-* quants)
    stem = re.sub(r"\.(gguf|basalt|ninfer|strata)$", "", raw_name, flags=re.IGNORECASE)
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"[-_](?:(?:ud[-_])?(?:i?q\d(?:_[0-9a-z]+)*|f16|bf16|fp8|nvfp4|mxfp4|exl3(?:[-_][0-9.]+bpw)?|int[48]|tq[12]_0)|gguf)$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[-_]gguf$", "", cleaned, flags=re.IGNORECASE)
    lower = cleaned.lower()
    arch = (artifact.arch or "").lower()

    # Canonical family normalization for NemoChonk (Mistral 5) and Muse Glimmer (Meta)
    if arch == "nemochonk" or "nemochonk" in lower:
        if "flash" in lower or "422b" in lower:
            return "NemoChonk Flash 422B-A24B"
        if "nano" in lower or "95b" in lower:
            return "NemoChonk Nano 95B-A7B"
        return "NemoChonk"
    if (
        arch in {"muse-glimmer", "muse-spark"}
        or "muse-glimmer" in lower
        or "muse_glimmer" in lower
        or "glimmer" in lower
    ):
        if "1.5" in lower:
            return "Muse Glimmer 1.5 30B"
        if "spark" in lower or arch == "muse-spark":
            return "Muse Spark"
        return "Muse Glimmer 30B"

    return cleaned.replace("_", " ").strip() or stem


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


def _model_stem_prefix(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(
        r"[-_.](?:(?:ud[-_])?(?:i?q\d(?:_[0-9a-z]+)*|f16|f32|bf16|fp8|nvfp4|mxfp4|exl3(?:[-_][0-9.]+bpw)?|int[48]|tq[12]_0))$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return stem.lower().strip("-_.")


def _count_base_models_in_dir(directory: Path) -> int:
    count = 0
    seen_prefixes: set[str] = set()
    for p in directory.iterdir():
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.startswith(".") or low.endswith(".part"):
            continue
        if low.endswith(".gguf") and not _is_companion_gguf_filename(low):
            shard_m = _SHARD_RE.match(p.name)
            if shard_m:
                seen_prefixes.add(shard_m.group(1).lower())
            else:
                count += 1
        elif low.endswith((".basalt", ".ninfer", ".strata")):
            count += 1
    return count + len(seen_prefixes)


_MANAGED_FORMAT_DIRS: frozenset[str] = frozenset(
    {"gguf", "basalt", "ninfer", "strata", "exl3", "safetensors"}
)


def _companion_search_dirs(directory: Path) -> list[Path]:
    """Return the artifact's directory plus sibling quant subdirs in managed layout."""
    dirs = [directory]
    parent = directory.parent
    if parent.name.lower() in _MANAGED_FORMAT_DIRS and parent.is_dir():
        for child in sorted(parent.iterdir()):
            if child.is_dir() and child != directory:
                dirs.append(child)
    return dirs


def _find_companion_file(
    directory: Path,
    patterns: tuple[str, ...],
    *,
    stem_prefix: str | None = None,
) -> str | None:
    for search_dir in _companion_search_dirs(directory):
        matches: list[Path] = []
        for pat in patterns:
            matches.extend(sorted(p for p in search_dir.glob(pat) if p.is_file()))
        if not matches:
            continue
        if stem_prefix:
            prefixed = [m for m in matches if m.name.lower().startswith(stem_prefix)]
            if prefixed:
                return str(prefixed[0].resolve())
            if search_dir == directory and _count_base_models_in_dir(search_dir) > 1:
                continue
        return str(matches[0].resolve())
    return None


def _find_all_companion_files(
    directory: Path,
    *,
    stem_prefix: str | None = None,
) -> list[dict[str, Any]]:
    """Discover sibling mmproj/vision/audio/media/drafter files in a model directory."""
    patterns: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("mmproj", ("*mmproj*.gguf", "*mmproj*.safetensors", "*mmproj*.bin")),
        ("vision", ("*vision*.gguf", "*clip*.gguf", "*perception*.gguf")),
        ("audio", ("*audio*.gguf", "*whisper*.gguf")),
        ("media", ("*media*.gguf", "*projector*.gguf")),
        ("drafter", ("*draft*.gguf", "*dflash*.gguf", "*dflash*.basalt", "*mtp*.gguf")),
    )
    discovered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for search_dir in _companion_search_dirs(directory):
        allow_unprefixed = True
        if stem_prefix and search_dir == directory and _count_base_models_in_dir(search_dir) > 1:
            allow_unprefixed = False
        for kind, globs in patterns:
            for pat in globs:
                for match in sorted(search_dir.glob(pat)):
                    if not match.is_file():
                        continue
                    if stem_prefix and not allow_unprefixed and not match.name.lower().startswith(stem_prefix):
                        continue
                    resolved = str(match.resolve())
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                    discovered.append(
                        {
                            "kind": kind,
                            "name": match.name,
                            "path": resolved,
                            "size_bytes": match.stat().st_size,
                        }
                    )
    return discovered


def _is_companion_gguf_filename(name_lower: str) -> bool:
    return any(
        tok in name_lower
        for tok in (
            "mmproj",
            "projector",
            "-vision-",
            "_vision_",
            "vision_encoder",
            "perception",
            "-audio-",
            "_audio_",
            "audio_encoder",
            "whisper",
            "dflash",
            "-draft",
            "_draft",
            "-mtp",
            "_mtp",
        )
    )


def _parse_hf_config_json(config_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_hf_model_dims(cfg: dict[str, Any]) -> dict[str, Any]:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    n_layer = text_cfg.get("num_hidden_layers")
    n_head = text_cfg.get("num_attention_heads")
    n_head_kv = text_cfg.get("num_key_value_heads") or n_head
    head_dim = text_cfg.get("head_dim")
    if head_dim is None and text_cfg.get("hidden_size") and n_head:
        head_dim = int(text_cfg["hidden_size"]) // int(n_head)
    sliding_window = text_cfg.get("sliding_window")
    return {
        "arch": cfg.get("model_type") or text_cfg.get("model_type"),
        "n_layer": int(n_layer) if isinstance(n_layer, int) else None,
        "n_head_kv": int(n_head_kv) if isinstance(n_head_kv, int) else None,
        "head_dim": int(head_dim) if isinstance(head_dim, int) else None,
        "n_ctx_train": (
            int(text_cfg["max_position_embeddings"])
            if isinstance(text_cfg.get("max_position_embeddings"), int)
            else None
        ),
        "n_expert": (
            int(text_cfg["num_local_experts"])
            if isinstance(text_cfg.get("num_local_experts"), int)
            else None
        ),
        "n_expert_used": (
            int(text_cfg["num_experts_per_tok"])
            if isinstance(text_cfg.get("num_experts_per_tok"), int)
            else None
        ),
        "sliding_window": int(sliding_window) if isinstance(sliding_window, int) else None,
    }


def _parse_hf_quant_info(cfg: dict[str, Any]) -> tuple[str | None, float | None, dict[str, Any]]:
    """Extract canonical quant scheme, effective bits, and metadata from HF config.json."""
    qcfg = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else {}
    quant_meta: dict[str, Any] = {}
    scheme: str | None = None
    bits: float | None = None

    raw_method = str(qcfg.get("quant_method") or "").strip().lower()
    if raw_method:
        quant_meta["quant_method"] = raw_method
        scheme = _HF_QUANT_METHOD_MAP.get(raw_method, raw_method.upper().replace("-", "_"))

    raw_bits = qcfg.get("bits")
    if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool):
        bits = float(raw_bits)
        quant_meta["bits"] = raw_bits

    group_size = qcfg.get("group_size")
    if isinstance(group_size, int) and not isinstance(group_size, bool):
        quant_meta["group_size"] = group_size

    if "desc_act" in qcfg and isinstance(qcfg.get("desc_act"), bool):
        quant_meta["desc_act"] = qcfg["desc_act"]

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    raw_dtype = str(cfg.get("torch_dtype") or text_cfg.get("torch_dtype") or "").strip().lower()
    if raw_dtype:
        quant_meta["torch_dtype"] = raw_dtype
        if scheme is None:
            scheme = _HF_DTYPE_MAP.get(raw_dtype, raw_dtype.upper())

    if scheme is None:
        scheme = "BF16"
    if bits is None:
        bits = _lookup_quant_bpw(scheme)

    return scheme, bits, quant_meta


def _effective_kv_ratio_for_arch(arch: str | None) -> float | None:
    if not arch:
        return None
    return _ARCH_EFFECTIVE_KV_RATIO.get(arch.lower())


def _stable_file_artifact_id(resolved: Path, total_size: int) -> str:
    digest = hashlib.sha256(f"file:{resolved}:{total_size}".encode()).hexdigest()
    return f"sha256:{digest[:16]}"


def _stable_dir_artifact_id(resolved: Path, config_json: Path, canonical_weights: list[Path]) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"dir:{resolved}".encode())
    if config_json.is_file():
        hasher.update(config_json.read_bytes())
    for wf in canonical_weights:
        hasher.update(f":{wf.name}:{wf.stat().st_size}".encode())
    return f"sha256:{hasher.hexdigest()[:16]}"


_NON_EXL3_QUANT_METHODS: frozenset[str] = frozenset(
    {"awq", "gptq", "fp8", "compressed-tensors", "modelopt", "nvfp4", "mxfp4", "bitsandbytes", "marlin", "exl2"}
)


def _is_exl3_qcfg(qcfg: dict[str, Any]) -> bool:
    for key in ("quant_method", "format", "quant_format"):
        val = str(qcfg.get(key) or "").strip().lower()
        if "exl3" in val or "exllamav3" in val:
            return True
    return False


def inspect_gguf_artifact(
    path: Path,
    *,
    root_id: str | None = None,
    compute_sha256: bool = True,
    header: GgufHeaderInfo | None = None,
) -> ModelArtifact:
    """Parse a GGUF model file (or first shard) into a canonical ModelArtifact."""
    resolved = path.resolve()
    if header is None:
        header = parse_gguf_header(resolved)
    shards = find_gguf_shards(resolved)
    total_size = sum(p.stat().st_size for p in shards)

    artifact_id = _stable_file_artifact_id(resolved, total_size)
    content_sha256 = compute_file_sha256(resolved) if compute_sha256 else None

    # Union unique ggml_type IDs across every shard in the split GGUF set
    all_type_ids: set[int] = set(header.ggml_type_ids)
    for shard in shards:
        if shard.resolve() == resolved:
            continue
        try:
            shard_hdr = parse_gguf_header(shard)
            all_type_ids.update(shard_hdr.ggml_type_ids)
        except GgufParseError:
            continue

    type_names: set[str] = set()
    unknown_type_ids: set[int] = set()
    for tid in all_type_ids:
        if tid in _GGML_TYPE_NAMES:
            type_names.add(_GGML_TYPE_NAMES[tid])
        else:
            unknown_type_ids.add(tid)

    quant_meta: dict[str, Any] = {}
    if type_names:
        quant_meta["ggml_types"] = sorted(type_names)
    if unknown_type_ids:
        quant_meta["unknown_ggml_type_ids"] = sorted(unknown_type_ids)

    quant_scheme: str | None = header.quant
    if quant_scheme is None and type_names:
        ik_hits = sorted(t for t in type_names if t in _IK_LLAMA_ONLY_TYPES)
        quantized_hits = sorted(t for t in type_names if t not in {"F32", "F16", "BF16", "F64"})
        if ik_hits:
            quant_scheme = ik_hits[0]
        elif quantized_hits:
            quant_scheme = quantized_hits[0]
        else:
            quant_scheme = sorted(type_names)[0]

    quant_bits = _lookup_quant_bpw(quant_scheme)

    stem_prefix = _model_stem_prefix(resolved)
    mmproj = _find_companion_file(
        resolved.parent,
        ("*mmproj*.gguf", "*vision*.gguf", "*clip*.gguf", "*perception*.gguf", "*projector*.gguf"),
        stem_prefix=stem_prefix,
    )
    drafter = _find_companion_file(
        resolved.parent,
        ("*draft*.gguf", "*dflash*.gguf", "*mtp*.gguf"),
        stem_prefix=stem_prefix,
    )
    companions = _find_all_companion_files(resolved.parent, stem_prefix=stem_prefix)

    meta: dict[str, Any] = {
        "gguf_version": header.version,
        "tensor_count": header.tensor_count,
        "has_chat_template": header.has_chat_template,
        "shard_count": len(shards),
        "shards": [str(p) for p in shards],
        "media_companions": companions,
    }
    if header.attention_layer_count is not None:
        meta["attention_layer_count"] = header.attention_layer_count
    if header.sliding_window is not None:
        meta["sliding_window"] = header.sliding_window
    eff_kv_ratio = _effective_kv_ratio_for_arch(header.arch)
    if eff_kv_ratio is not None:
        meta["effective_kv_ratio"] = eff_kv_ratio

    return ModelArtifact(
        artifact_id=artifact_id,
        name=header.name or resolved.stem,
        path=str(resolved),
        root_id=root_id,
        format="gguf",
        size_bytes=total_size,
        sha256=content_sha256 or "",
        content_sha256=content_sha256,
        arch=header.arch,
        quant=quant_scheme,
        quant_scheme=quant_scheme,
        quant_bits=quant_bits,
        quant_meta=quant_meta,
        n_layer=header.n_layer,
        n_head_kv=header.n_head_kv,
        head_dim=header.head_dim,
        n_ctx_train=header.n_ctx_train,
        n_expert=header.n_expert,
        n_expert_used=header.n_expert_used,
        mmproj_path=mmproj,
        drafter_path=drafter,
        metadata=meta,
    )


def inspect_single_container_artifact(
    path: Path,
    fmt: ArtifactFormat,
    *,
    root_id: str | None = None,
    compute_sha256: bool = True,
) -> ModelArtifact:
    """Inspect a `.basalt`, `.ninfer`, or `.strata` single-file pack."""
    resolved = path.resolve()
    size_bytes = resolved.stat().st_size
    artifact_id = _stable_file_artifact_id(resolved, size_bytes)
    content_sha256 = compute_file_sha256(resolved) if compute_sha256 else None
    sibling_cfg = resolved.parent / "config.json"
    dims = _extract_hf_model_dims(_parse_hf_config_json(sibling_cfg)) if sibling_cfg.is_file() else {}
    quant_match = _QUANT_FILENAME_RE.search(resolved.name)
    default_quant = "NVFP4" if fmt == "basalt" else (quant_match.group(1).upper() if quant_match else None)
    stem_prefix = _model_stem_prefix(resolved)
    mmproj = _find_companion_file(
        resolved.parent,
        ("*mmproj*", "*vision*.gguf", "*vision*.safetensors"),
        stem_prefix=stem_prefix,
    )
    drafter = _find_companion_file(
        resolved.parent,
        ("*draft*", "*dflash*", "*mtp*"),
        stem_prefix=stem_prefix,
    )
    companions = _find_all_companion_files(resolved.parent, stem_prefix=stem_prefix)
    meta: dict[str, Any] = {"media_companions": companions} if companions else {}
    eff_kv_ratio = _effective_kv_ratio_for_arch(dims.get("arch"))
    if eff_kv_ratio is not None:
        meta["effective_kv_ratio"] = eff_kv_ratio
    if dims.get("sliding_window") is not None:
        meta["sliding_window"] = dims["sliding_window"]
    return ModelArtifact(
        artifact_id=artifact_id,
        name=resolved.stem,
        path=str(resolved),
        root_id=root_id,
        format=fmt,
        size_bytes=size_bytes,
        sha256=content_sha256 or "",
        content_sha256=content_sha256,
        arch=dims.get("arch"),
        quant=default_quant,
        quant_scheme=default_quant,
        quant_bits=_lookup_quant_bpw(default_quant),
        n_layer=dims.get("n_layer"),
        n_head_kv=dims.get("n_head_kv"),
        head_dim=dims.get("head_dim"),
        n_ctx_train=dims.get("n_ctx_train"),
        n_expert=dims.get("n_expert"),
        n_expert_used=dims.get("n_expert_used"),
        mmproj_path=mmproj,
        drafter_path=drafter,
        metadata=meta,
    )


def _canonical_dir_weight_files(directory: Path) -> list[Path]:
    """Return canonical model weight files for stable directory artifact hashing."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for pat in ("*.safetensors", "*.exl3", "*.bin", "*.strata"):
        for p in sorted(directory.glob(pat)):
            if not p.is_file():
                continue
            low = p.name.lower()
            if low.startswith(".") or low.endswith(".part") or _is_companion_gguf_filename(low):
                continue
            if p not in seen:
                seen.add(p)
                candidates.append(p)
    return sorted(candidates, key=lambda p: p.name)


def _matches_dir_markers(directory: Path, markers: list[str]) -> bool:
    if not markers:
        return False
    for marker in markers:
        if any(c in marker for c in "*?[]"):
            if not any(p.is_file() for p in directory.glob(marker)):
                return False
        else:
            if not (directory / marker).is_file():
                return False
    return True


def inspect_directory_artifact(
    directory: Path,
    *,
    root_id: str | None = None,
    compute_sha256: bool = True,
    dir_markers: list[tuple[str, list[str]]] | None = None,
) -> ModelArtifact | None:
    """Inspect a model directory (EXL3, Strata pack, Basalt dir, NInfer dir, or safetensors)."""
    resolved = directory.resolve()
    config_json = resolved / "config.json"
    quant_json = resolved / "quant_config.json"
    strata_manifest = resolved / "strata_manifest.json"
    safetensors = sorted(resolved.glob("*.safetensors"))

    fmt: ArtifactFormat | None = None
    quant_scheme: str | None = None
    quant_bits: float | None = None
    quant_meta: dict[str, Any] = {}

    cfg = _parse_hf_config_json(config_json) if config_json.is_file() else {}

    if strata_manifest.is_file():
        fmt = "strata"
    elif quant_json.is_file() and safetensors:
        qcfg = _parse_hf_config_json(quant_json)
        qmethod = str(qcfg.get("quant_method", "")).strip().lower()
        if _is_exl3_qcfg(qcfg) or (
            not qmethod
            and ("exl3" in resolved.name.lower() or "exllamav3" in resolved.name.lower())
        ):
            fmt = "exl3"
            bpw = qcfg.get("bits") or qcfg.get("bpw")
            quant_scheme = f"EXL3-{bpw}bpw" if bpw is not None else "EXL3"
            if isinstance(bpw, (int, float)) and not isinstance(bpw, bool):
                quant_bits = float(bpw)
                quant_meta["bits"] = bpw
            if qmethod:
                quant_meta["quant_method"] = qmethod
        elif config_json.is_file():
            fmt = "safetensors"
            merged_cfg = dict(cfg)
            if not isinstance(merged_cfg.get("quantization_config"), dict):
                merged_cfg["quantization_config"] = qcfg
            quant_scheme, quant_bits, quant_meta = _parse_hf_quant_info(merged_cfg)
    elif config_json.is_file() and safetensors:
        qcfg = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else {}
        qmethod = str(qcfg.get("quant_method", "")).strip().lower()
        if _is_exl3_qcfg(qcfg) or (
            qmethod not in _NON_EXL3_QUANT_METHODS
            and ("exl3" in resolved.name.lower() or "exllamav3" in resolved.name.lower())
        ):
            fmt = "exl3"
            bpw = qcfg.get("bits") or qcfg.get("bpw")
            quant_scheme = f"EXL3-{bpw}bpw" if bpw is not None else "EXL3"
            quant_bits = float(bpw) if isinstance(bpw, (int, float)) and not isinstance(bpw, bool) else _lookup_quant_bpw("EXL3")
            if qmethod:
                quant_meta["quant_method"] = qmethod
        else:
            fmt = "safetensors"
            quant_scheme, quant_bits, quant_meta = _parse_hf_quant_info(cfg)
    elif dir_markers:
        for marker_fmt, markers in dir_markers:
            if _matches_dir_markers(resolved, markers):
                fmt = marker_fmt
                if cfg:
                    quant_scheme, quant_bits, quant_meta = _parse_hf_quant_info(cfg)
                break

    if fmt is None:
        return None

    dims = _extract_hf_model_dims(cfg)
    canonical_weights = _canonical_dir_weight_files(resolved)
    total_size = sum(f.stat().st_size for f in canonical_weights)

    artifact_id = _stable_dir_artifact_id(resolved, config_json, canonical_weights)
    content_sha256: str | None = None
    if compute_sha256:
        hasher = hashlib.sha256()
        if config_json.is_file():
            hasher.update(config_json.read_bytes())
        for wf in canonical_weights[:1]:
            hasher.update(compute_file_sha256(wf).encode("ascii"))
        content_sha256 = hasher.hexdigest()

    mmproj = _find_companion_file(resolved, ("*mmproj*",)) or _find_companion_file(
        resolved.parent, ("*mmproj*",), stem_prefix=resolved.name.lower()
    )
    has_embedded_vision = isinstance(cfg.get("vision_config"), dict)
    has_embedded_audio = isinstance(cfg.get("audio_config"), dict)
    meta: dict[str, Any] = {
        "file_count": len(canonical_weights),
        "has_embedded_vision": has_embedded_vision,
        "has_embedded_audio": has_embedded_audio,
        "media_companions": _find_all_companion_files(resolved),
    }
    eff_kv_ratio = _effective_kv_ratio_for_arch(dims.get("arch"))
    if eff_kv_ratio is not None:
        meta["effective_kv_ratio"] = eff_kv_ratio
    if dims.get("sliding_window") is not None:
        meta["sliding_window"] = dims["sliding_window"]

    return ModelArtifact(
        artifact_id=artifact_id,
        name=resolved.name,
        path=str(resolved),
        root_id=root_id,
        format=fmt,
        size_bytes=total_size,
        sha256=content_sha256 or "",
        content_sha256=content_sha256,
        arch=dims.get("arch"),
        quant=quant_scheme,
        quant_scheme=quant_scheme,
        quant_bits=quant_bits,
        quant_meta=quant_meta,
        n_layer=dims.get("n_layer"),
        n_head_kv=dims.get("n_head_kv"),
        head_dim=dims.get("head_dim"),
        n_ctx_train=dims.get("n_ctx_train"),
        n_expert=dims.get("n_expert"),
        n_expert_used=dims.get("n_expert_used"),
        mmproj_path=mmproj,
        metadata=meta,
    )


def _should_skip_scan_path(path: Path, root_dir: Path) -> bool:
    """Skip `.part` files, hidden files/directories (`.*`), and HF cache internals (`blobs/`, `.git/`)."""
    try:
        rel_parts = path.relative_to(root_dir).parts
    except ValueError:
        rel_parts = path.parts
    for part in rel_parts:
        if part.startswith(".") or part == "blobs":
            return True
    return path.name.lower().endswith(".part")


def _load_manifest_format_detectors(
    engine_registry: Any | None,
) -> tuple[dict[str, str], list[tuple[str, list[str]]]]:
    """Derive single-file extension and directory marker detectors from EngineRegistry manifests."""
    extensions: dict[str, str] = dict(_DEFAULT_FILE_EXTENSIONS)
    dir_markers: list[tuple[str, list[str]]] = []
    seen_markers: set[tuple[str, tuple[str, ...]]] = set()

    if engine_registry is None:
        return extensions, dir_markers

    for manifest in engine_registry.list_manifests():
        for accept in manifest.accepts:
            for ext in accept.detect.extensions:
                ext_norm = ext.strip().lower()
                if ext_norm and not ext_norm.startswith("."):
                    ext_norm = f".{ext_norm}"
                if ext_norm and ext_norm not in extensions:
                    extensions[ext_norm] = accept.format
            if accept.detect.dir_markers:
                key = (accept.format, tuple(accept.detect.dir_markers))
                if key not in seen_markers:
                    seen_markers.add(key)
                    dir_markers.append((accept.format, list(accept.detect.dir_markers)))

    return extensions, dir_markers


class ArtifactRegistry:
    """Indexes local `data/models/` and zero-copy external read-only model roots."""

    def __init__(
        self,
        workspace: Workspace,
        config_store: ConfigStore,
        *,
        engine_registry: Any | None = None,
    ) -> None:
        self.workspace = workspace
        self.config_store = config_store
        self.engine_registry = engine_registry
        self._file_extensions, self._dir_markers = _load_manifest_format_detectors(engine_registry)

    def refresh_detectors(self, engine_registry: Any | None = None) -> None:
        if engine_registry is not None:
            self.engine_registry = engine_registry
        self._file_extensions, self._dir_markers = _load_manifest_format_detectors(self.engine_registry)

    @property
    def index_path(self) -> Path:
        return self.workspace.cache_dir / "artifacts_index.json"

    def list_roots(self) -> list[dict[str, Any]]:
        settings = self.config_store.load_settings()
        roots: list[dict[str, Any]] = [
            {"root_id": "managed", "path": str(self.workspace.models_dir.resolve()), "read_only": False}
        ]
        for idx, ext in enumerate(settings.external_model_roots):
            roots.append(
                {"root_id": f"ext-{idx}", "path": str(Path(ext).expanduser().resolve()), "read_only": True}
            )
        return roots

    def add_external_root(self, path: str | Path) -> list[str]:
        resolved = str(Path(path).expanduser().resolve())
        if not Path(resolved).is_dir():
            raise FileNotFoundError(f"External model root directory does not exist: {resolved}")
        settings = self.config_store.load_settings()
        if resolved not in settings.external_model_roots:
            settings.external_model_roots.append(resolved)
            self.config_store.save_settings(settings)
        return list(settings.external_model_roots)

    def remove_external_root(self, path: str | Path) -> list[str]:
        resolved = str(Path(path).expanduser().resolve())
        settings = self.config_store.load_settings()
        settings.external_model_roots = [r for r in settings.external_model_roots if r != resolved]
        self.config_store.save_settings(settings)
        return list(settings.external_model_roots)

    def _scan_root(self, root_dir: Path, root_id: str, *, compute_sha256: bool) -> list[ModelArtifact]:
        if not root_dir.is_dir():
            return []

        found: list[ModelArtifact] = []
        seen_paths: set[str] = set()
        matched_dirs: list[Path] = []

        # 1. Directory-based artifacts first (EXL3, Strata packs, safetensors) so matched dirs do not emit duplicate children
        candidate_dirs = [root_dir, *(p for p in sorted(root_dir.rglob("*")) if p.is_dir())]
        for cand_dir in candidate_dirs:
            if cand_dir != root_dir and _should_skip_scan_path(cand_dir, root_dir):
                continue
            resolved_dir = cand_dir.resolve()
            if any(resolved_dir.is_relative_to(md) for md in matched_dirs):
                continue
            art = inspect_directory_artifact(
                cand_dir,
                root_id=root_id,
                compute_sha256=compute_sha256,
                dir_markers=self._dir_markers,
            )
            if art is not None and art.path not in seen_paths:
                seen_paths.add(art.path)
                matched_dirs.append(resolved_dir)
                found.append(art)

        # 2. Single-file artifacts (manifest-driven extensions; defaults: .gguf, .basalt, .ninfer, .strata)
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file():
                continue
            if _should_skip_scan_path(path, root_dir):
                continue
            resolved_path = path.resolve()
            if any(resolved_path.is_relative_to(md) for md in matched_dirs):
                continue
            low = path.name.lower()
            matched_fmt: str | None = None
            for ext, fmt_name in self._file_extensions.items():
                if low.endswith(ext):
                    matched_fmt = fmt_name
                    break
            if matched_fmt is None:
                continue

            if matched_fmt == "gguf":
                # Skip companion mmproj/vision/projector files and non-first GGUF shards
                if _is_companion_gguf_filename(low):
                    continue
                shard_m = _SHARD_RE.match(path.name)
                if shard_m and int(shard_m.group(2)) != 1:
                    continue
                try:
                    header = parse_gguf_header(path)
                    if header.general_type == "adapter" or (header.arch or "").lower() in {
                        "clip",
                        "projector",
                        "whisper",
                        "audio",
                        "draft",
                    }:
                        continue  # LoRA adapters & mmproj/vision/audio/draft companions are not base LLMs
                    art = inspect_gguf_artifact(
                        path,
                        root_id=root_id,
                        compute_sha256=compute_sha256,
                        header=header,
                    )
                    if art.path not in seen_paths:
                        seen_paths.add(art.path)
                        found.append(art)
                except GgufParseError:
                    continue
            else:
                art = inspect_single_container_artifact(
                    path, matched_fmt, root_id=root_id, compute_sha256=compute_sha256
                )
                if art.path not in seen_paths:
                    seen_paths.add(art.path)
                    found.append(art)

        return found

    def scan(self, *, compute_sha256: bool = False) -> list[ModelArtifact]:
        """Scan managed models and all zero-copy external roots, caching results to disk."""
        artifacts: list[ModelArtifact] = []
        for root in self.list_roots():
            artifacts.extend(
                self._scan_root(Path(root["path"]), root["root_id"], compute_sha256=compute_sha256)
            )
        self.workspace.ensure_layout()
        atomic_write_json(
            self.index_path,
            {"schema_version": 1, "artifacts": [a.model_dump(mode="json") for a in artifacts]},
        )
        return artifacts

    def list_artifacts(self, *, rescan: bool = False) -> list[ModelArtifact]:
        if rescan or not self.index_path.exists():
            return self.scan()
        data = read_json(self.index_path)
        return [ModelArtifact.model_validate(item) for item in data.get("artifacts", [])]

    def get_artifact(self, artifact_id: str) -> ModelArtifact | None:
        for art in self.list_artifacts():
            if (
                art.artifact_id == artifact_id
                or (art.content_sha256 and art.content_sha256 == artifact_id)
                or (art.sha256 and art.sha256 == artifact_id)
            ):
                return art
        return None

    def scan_media_companions(self) -> list[dict[str, Any]]:
        """Discover all standalone mmproj, vision, audio, media, and drafter files across all roots."""
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for root in self.list_roots():
            root_dir = Path(root["path"])
            if not root_dir.is_dir():
                continue
            dirs = [root_dir, *(p for p in sorted(root_dir.rglob("*")) if p.is_dir())]
            for d in dirs:
                for item in _find_all_companion_files(d):
                    if item["path"] not in seen:
                        seen.add(item["path"])
                        results.append({**item, "root_id": root["root_id"]})
        return results
