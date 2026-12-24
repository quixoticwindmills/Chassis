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

_QUANT_FILENAME_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:I?Q[1-8]_[01KLMNSX_]+|BF16|F16|F32|FP8|NVFP4|MXFP4|EXL3|TQ[12]_0))(?:[-_.]|$)",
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
    attention_layer_count: int | None = None
    sliding_window: int | None = None
    has_chat_template: bool = False
    general_type: str | None = None
    raw_kv: dict[str, Any] = field(default_factory=dict)


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GgufParseError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes)")
    return data


def _read_string(fh: BinaryIO, max_len: int = 1_048_576) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > max_len:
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
            if not capture_arrays or count > 256:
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
            capture = not key.startswith("tokenizer.ggml.")
            value = _read_value(fh, val_type, capture_arrays=capture)
            if capture or key == "tokenizer.chat_template":
                kv[key] = value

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


def _find_companion_file(directory: Path, patterns: tuple[str, ...]) -> str | None:
    for pat in patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return str(matches[0].resolve())
    return None


def _find_all_companion_files(directory: Path) -> list[dict[str, Any]]:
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
    for kind, globs in patterns:
        for pat in globs:
            for match in sorted(directory.glob(pat)):
                if not match.is_file():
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
        for tok in ("mmproj", "projector", "-vision-", "_vision_", "vision_encoder", "perception")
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
    }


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
        sha256 = hashlib.sha256(f"{resolved}:{total_size}".encode()).hexdigest()

    mmproj = _find_companion_file(
        resolved.parent,
        ("*mmproj*.gguf", "*vision*.gguf", "*clip*.gguf", "*perception*.gguf", "*projector*.gguf"),
    )
    drafter = _find_companion_file(resolved.parent, ("*draft*.gguf", "*dflash*.gguf", "*mtp*.gguf"))
    companions = _find_all_companion_files(resolved.parent)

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
    sha256 = (
        compute_file_sha256(resolved)
        if compute_sha256
        else hashlib.sha256(f"{resolved}:{size_bytes}".encode()).hexdigest()
    )
    sibling_cfg = resolved.parent / "config.json"
    dims = _extract_hf_model_dims(_parse_hf_config_json(sibling_cfg)) if sibling_cfg.is_file() else {}
    quant_match = _QUANT_FILENAME_RE.search(resolved.name)
    default_quant = "NVFP4" if fmt == "basalt" else (quant_match.group(1).upper() if quant_match else None)
    mmproj = _find_companion_file(
        resolved.parent,
        ("*mmproj*", "*vision*.gguf", "*vision*.safetensors"),
    )
    drafter = _find_companion_file(
        resolved.parent,
        ("*draft*", "*dflash*", "*mtp*"),
    )
    companions = _find_all_companion_files(resolved.parent)
    return ModelArtifact(
        artifact_id=f"sha256:{sha256[:16]}",
        name=resolved.stem,
        path=str(resolved),
        root_id=root_id,
        format=fmt,
        size_bytes=size_bytes,
        sha256=sha256,
        arch=dims.get("arch"),
        quant=default_quant,
        n_layer=dims.get("n_layer"),
        n_head_kv=dims.get("n_head_kv"),
        head_dim=dims.get("head_dim"),
        n_ctx_train=dims.get("n_ctx_train"),
        n_expert=dims.get("n_expert"),
        n_expert_used=dims.get("n_expert_used"),
        mmproj_path=mmproj,
        drafter_path=drafter,
        metadata={"media_companions": companions} if companions else {},
    )


def inspect_directory_artifact(
    directory: Path,
    *,
    root_id: str | None = None,
    compute_sha256: bool = True,
) -> ModelArtifact | None:
    """Inspect a model directory (EXL3, Strata pack, Basalt dir, NInfer dir, or safetensors)."""
    resolved = directory.resolve()
    config_json = resolved / "config.json"
    quant_json = resolved / "quant_config.json"
    strata_manifest = resolved / "strata_manifest.json"
    safetensors = sorted(resolved.glob("*.safetensors"))

    fmt: ArtifactFormat | None = None
    quant: str | None = None

    if strata_manifest.is_file():
        fmt = "strata"
    elif quant_json.is_file() and safetensors:
        qcfg = _parse_hf_config_json(quant_json)
        qmethod = str(qcfg.get("quant_method", "")).lower()
        if "exl3" in qmethod or "exl3" in resolved.name.lower() or "bits" in qcfg:
            fmt = "exl3"
            bpw = qcfg.get("bits") or qcfg.get("bpw")
            quant = f"EXL3-{bpw}bpw" if bpw is not None else "EXL3"
    elif config_json.is_file() and safetensors:
        cfg = _parse_hf_config_json(config_json)
        qcfg = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else {}
        if "exl3" in str(qcfg.get("quant_method", "")).lower() or "exl3" in resolved.name.lower():
            fmt = "exl3"
            quant = "EXL3"
        else:
            fmt = "safetensors"
            quant = str(qcfg.get("quant_method") or cfg.get("torch_dtype") or "BF16")

    if fmt is None:
        return None

    cfg = _parse_hf_config_json(config_json) if config_json.is_file() else {}
    dims = _extract_hf_model_dims(cfg)
    weight_files = safetensors or sorted(resolved.glob("*.*"))
    total_size = sum(f.stat().st_size for f in weight_files if f.is_file())

    if compute_sha256 and config_json.is_file():
        hasher = hashlib.sha256()
        hasher.update(config_json.read_bytes())
        for wf in weight_files[:1]:
            if wf.is_file():
                hasher.update(compute_file_sha256(wf).encode("ascii"))
        sha256 = hasher.hexdigest()
    else:
        sha256 = hashlib.sha256(f"{resolved}:{total_size}".encode()).hexdigest()

    mmproj = _find_companion_file(resolved, ("*mmproj*",)) or _find_companion_file(
        resolved.parent, ("*mmproj*",)
    )
    has_embedded_vision = isinstance(cfg.get("vision_config"), dict)
    has_embedded_audio = isinstance(cfg.get("audio_config"), dict)
    return ModelArtifact(
        artifact_id=f"sha256:{sha256[:16]}",
        name=resolved.name,
        path=str(resolved),
        root_id=root_id,
        format=fmt,
        size_bytes=total_size,
        sha256=sha256,
        arch=dims.get("arch"),
        quant=quant,
        n_layer=dims.get("n_layer"),
        n_head_kv=dims.get("n_head_kv"),
        head_dim=dims.get("head_dim"),
        n_ctx_train=dims.get("n_ctx_train"),
        n_expert=dims.get("n_expert"),
        n_expert_used=dims.get("n_expert_used"),
        mmproj_path=mmproj,
        metadata={
            "file_count": len(weight_files),
            "has_embedded_vision": has_embedded_vision,
            "has_embedded_audio": has_embedded_audio,
            "media_companions": _find_all_companion_files(resolved),
        },
    )


class ArtifactRegistry:
    """Indexes local `data/models/` and zero-copy external read-only model roots."""

    def __init__(self, workspace: Workspace, config_store: ConfigStore) -> None:
        self.workspace = workspace
        self.config_store = config_store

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

        # 1. Single-file artifacts: .gguf, .basalt, .ninfer, .strata
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file():
                continue
            low = path.name.lower()
            if low.endswith(".gguf"):
                # Skip companion mmproj/vision/projector files and non-first GGUF shards
                if _is_companion_gguf_filename(low):
                    continue
                shard_m = _SHARD_RE.match(path.name)
                if shard_m and int(shard_m.group(2)) != 1:
                    continue
                try:
                    header = parse_gguf_header(path)
                    if header.general_type == "adapter" or (header.arch or "").lower() in {"clip", "projector"}:
                        continue  # LoRA adapters & mmproj/vision projectors are companions, not base LLMs
                    art = inspect_gguf_artifact(path, root_id=root_id, compute_sha256=compute_sha256)
                    if art.path not in seen_paths:
                        seen_paths.add(art.path)
                        found.append(art)
                except GgufParseError:
                    continue
            elif low.endswith(".basalt"):
                art = inspect_single_container_artifact(
                    path, "basalt", root_id=root_id, compute_sha256=compute_sha256
                )
                found.append(art)
            elif low.endswith(".ninfer"):
                art = inspect_single_container_artifact(
                    path, "ninfer", root_id=root_id, compute_sha256=compute_sha256
                )
                found.append(art)
            elif low.endswith(".strata"):
                art = inspect_single_container_artifact(
                    path, "strata", root_id=root_id, compute_sha256=compute_sha256
                )
                found.append(art)

        # 2. Directory-based artifacts (EXL3, Strata packs, safetensors)
        candidate_dirs = [root_dir, *(p for p in sorted(root_dir.rglob("*")) if p.is_dir())]
        for cand_dir in candidate_dirs:
            art = inspect_directory_artifact(cand_dir, root_id=root_id, compute_sha256=compute_sha256)
            if art is not None and art.path not in seen_paths:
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
            if art.artifact_id == artifact_id or art.sha256 == artifact_id:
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
