"""Artifact inspection helpers: GGUF, single-container, and directory artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from chassis.core.models import ArtifactFormat, ModelArtifact
from chassis.library.gguf_parser import (
    _ARCH_EFFECTIVE_KV_RATIO,
    _GGML_TYPE_NAMES,
    _HF_DTYPE_MAP,
    _HF_QUANT_METHOD_MAP,
    _IK_LLAMA_ONLY_TYPES,
    _QUANT_FILENAME_RE,
    _SHARD_RE,
    GgufHeaderInfo,
    GgufParseError,
    _lookup_quant_bpw,
    compute_file_sha256,
    find_gguf_shards,
    parse_gguf_header,
)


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
        if low.endswith(".gguf") and not _is_companion_gguf_file(p):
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
    """Discover sibling companion files in a model directory."""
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
        candidates: list[tuple[str, Path]] = []
        for kind, globs in patterns:
            for pat in globs:
                candidates.extend((kind, match) for match in search_dir.glob(pat))
        for match in search_dir.iterdir():
            if match.is_file() and _is_abliteration_companion_gguf(match):
                candidates.append(("abliteration", match))
        for kind, match in sorted(candidates, key=lambda item: item[1].name.lower()):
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


_ABLITERATION_STRICT_TOKENS: tuple[str, ...] = (
    "control-vector",
    "control_vector",
    "cvec",
)
_ABLITERATION_AMBIGUOUS_TOKENS: tuple[str, ...] = (
    "decensor",
    "abliterat",
)
_ABLITERATION_GGUF_ARCHES: frozenset[str] = frozenset(
    {"abliteration", "decensor", "control_vector", "controlvector"}
)
_COMPANION_GGUF_ARCHES: frozenset[str] = frozenset(
    {
        "clip",
        "projector",
        "whisper",
        "audio",
        "draft",
        "abliteration",
        "decensor",
        "control_vector",
        "controlvector",
    }
)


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
            *_ABLITERATION_STRICT_TOKENS,
            "-draft",
            "_draft",
            "-mtp",
            "_mtp",
        )
    )


def _is_abliteration_companion_gguf(
    path: Path,
    *,
    header: GgufHeaderInfo | None = None,
) -> bool:
    """Distinguish abliteration/decensor/control-vector companions from full abliterated base LLMs."""
    low = path.name.lower()
    if not low.endswith(".gguf"):
        return False
    if any(tok in low for tok in _ABLITERATION_STRICT_TOKENS):
        return True
    has_ambiguous_name = any(tok in low for tok in _ABLITERATION_AMBIGUOUS_TOKENS)
    if header is None:
        if not has_ambiguous_name:
            return False
        try:
            header = parse_gguf_header(path)
        except (GgufParseError, OSError):
            return True

    arch = (header.arch or "").lower()
    gtype = (header.general_type or "").lower()
    if arch in _ABLITERATION_GGUF_ARCHES or gtype in {"control_vector", "controlvector"}:
        return True
    if any(k.startswith(("controlvector.", "decensor.", "cvec.")) for k in header.raw_kv):
        return True
    if has_ambiguous_name:
        looks_like_base_llm = (
            bool(arch)
            and arch not in _COMPANION_GGUF_ARCHES
            and (
                header.n_layer is not None
                or header.n_head is not None
                or header.n_ctx_train is not None
                or "general.file_type" in header.raw_kv
                or gtype == "model"
            )
        )
        return not looks_like_base_llm
    return False


def _is_companion_gguf_file(
    path: Path,
    *,
    header: GgufHeaderInfo | None = None,
) -> bool:
    low = path.name.lower()
    if _is_companion_gguf_filename(low):
        return True
    return _is_abliteration_companion_gguf(path, header=header)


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
