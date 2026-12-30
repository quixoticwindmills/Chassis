"""Model artifact header parsing (GGUF, Basalt, NInfer, Strata, EXL3, safetensors) and zero-copy root scanner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from chassis.core.config_store import ConfigStore, atomic_write_json, read_json
from chassis.core.models import ModelArtifact
from chassis.core.workspace import Workspace
from chassis.library.gguf_parser import (
    _SHARD_RE,
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_FLOAT64,
    GGUF_TYPE_INT8,
    GGUF_TYPE_INT16,
    GGUF_TYPE_INT32,
    GGUF_TYPE_INT64,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
    GgufHeaderInfo,
    GgufParseError,
    compute_file_sha256,
    find_gguf_shards,
    parse_gguf_header,
)
from chassis.library.inspectors import (
    _find_all_companion_files,
    _is_companion_gguf_filename,
    inspect_directory_artifact,
    inspect_gguf_artifact,
    inspect_single_container_artifact,
)

__all__ = [
    "GGUF_MAGIC",
    "GGUF_TYPE_ARRAY",
    "GGUF_TYPE_BOOL",
    "GGUF_TYPE_FLOAT32",
    "GGUF_TYPE_INT8",
    "GGUF_TYPE_INT16",
    "GGUF_TYPE_INT32",
    "GGUF_TYPE_INT64",
    "GGUF_TYPE_FLOAT64",
    "GGUF_TYPE_STRING",
    "GGUF_TYPE_UINT8",
    "GGUF_TYPE_UINT16",
    "GGUF_TYPE_UINT32",
    "GGUF_TYPE_UINT64",
    "GgufHeaderInfo",
    "GgufParseError",
    "ArtifactRegistry",
    "compute_file_sha256",
    "find_gguf_shards",
    "infer_family_name",
    "inspect_directory_artifact",
    "inspect_gguf_artifact",
    "inspect_single_container_artifact",
    "parse_gguf_header",
    "slugify_family_name",
]

_DEFAULT_FILE_EXTENSIONS: dict[str, str] = {
    ".gguf": "gguf",
    ".basalt": "basalt",
    ".ninfer": "ninfer",
    ".strata": "strata",
}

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
                # Skip companion files and non-first GGUF shards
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
                        "abliteration",
                        "decensor",
                        "control_vector",
                    }:
                        continue  # LoRA adapters & companion files are not base LLMs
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
        """Discover all standalone companion files across all roots."""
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
