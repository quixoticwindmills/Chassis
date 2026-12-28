"""Hugging Face Hub browser, optional HF_TOKEN storage, and resumable multi-file SHA-256 downloader."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from chassis.core.config_store import read_json
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]

STARTER_MODELS_PATH = Path(__file__).parent / "starter_models.json"

DEFAULT_SNAPSHOT_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "*.json",
    "*.jinja",
    "*.model",
    "*.txt",
)

_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_TAG_RE = re.compile(
    r"(?:^|[-_/.])("
    r"(?:UD[-_])?(?:I?Q[1-8]_[0-9A-Z_]+|TQ[12]_0|BF16|F16|F32|FP16|FP32|FP8|"
    r"AWQ(?:[-_]\d+bit)?|GPTQ(?:[-_]\d+bit)?|MARLIN|NVFP4|MXFP4|EXL3(?:[-_][0-9.]+bpw)?|INT[48])"
    r")(?:[-_/.]|$)",
    re.IGNORECASE,
)
_REPO_FORMAT_SUFFIX_RE = re.compile(
    r"[-_](?:gguf|awq|gptq|fp8|nvfp4|mxfp4|exl3|basalt|ninfer)$",
    re.IGNORECASE,
)
_CONTENT_RANGE_TOTAL_RE = re.compile(r"bytes\s+(\d+)-(\d+|\*)/(\d+|\*)", re.IGNORECASE)


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_rel_path(rel_path: str) -> PurePosixPath:
    """Validate and normalize a relative POSIX path, rejecting absolute paths and traversal."""
    if not rel_path or "\x00" in rel_path:
        raise ValueError(f"Invalid empty or NUL-containing path: {rel_path!r}")
    if "\\" in rel_path:
        raise ValueError(f"Backslashes are not allowed in relative path: {rel_path!r}")
    if rel_path.startswith("/"):
        raise ValueError(f"Absolute path is not allowed: {rel_path!r}")

    pure = PurePosixPath(rel_path)
    if pure.is_absolute():
        raise ValueError(f"Absolute path is not allowed: {rel_path!r}")

    parts: list[str] = []
    for part in rel_path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"Path traversal ('..') is not allowed: {rel_path!r}")
        if ":" in part and len(part) == 2 and part[0].isalpha():
            raise ValueError(f"Drive-prefixed path is not allowed: {rel_path!r}")
        parts.append(part)

    if not parts:
        raise ValueError(f"Path resolves to empty relative path: {rel_path!r}")
    return PurePosixPath(*parts)


def _validate_slug(value: str, label: str = "slug") -> str:
    """Validate a single path segment slug (no slashes, backslashes, or traversal)."""
    if not value or "\x00" in value:
        raise ValueError(f"Invalid {label}: {value!r}")
    if "/" in value or "\\" in value or value in {".", ".."} or ".." in value:
        raise ValueError(f"Path traversal or separator is not allowed in {label}: {value!r}")
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid {label}: {value!r}")
    return cleaned


def _safe_resolve_under(base: Path, rel: str | Path) -> Path:
    """Resolve `rel` under `base` and assert strict containment."""
    base_resolved = base.resolve()
    rel_posix = _validate_rel_path(str(rel))
    candidate = (base_resolved / Path(*rel_posix.parts)).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError(f"Resolved path escapes target directory: {rel!r}")
    return candidate


def _validate_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid repo_id: {repo_id!r}")
    parts = cleaned.split("/")
    if len(parts) != 2 or any(not p or p in {".", ".."} for p in parts):
        raise ValueError(f"Expected repo_id in 'owner/repo' format, got {repo_id!r}")
    return cleaned


def derive_family_slug(
    repo_id: str,
    *,
    family_slug: str | None = None,
) -> str:
    """Derive a collision-free lowercase family slug for `data/models/<family>/`."""
    if family_slug is not None and family_slug.strip():
        return _validate_slug(family_slug.strip().lower(), label="family_slug")
    repo_name = repo_id.strip().split("/")[-1]
    stripped = _REPO_FORMAT_SUFFIX_RE.sub("", repo_name)
    slug = re.sub(r"[^a-z0-9]+", "-", stripped.lower()).strip("-")
    return slug or "model"


def derive_format(
    *,
    filename: str | None = None,
    files: list[str] | None = None,
) -> str:
    """Infer canonical artifact format segment from filename or file list."""
    candidates = [filename] if filename else []
    if files:
        candidates.extend(files)
    lower_names = [c.lower() for c in candidates if c]
    if any(n.endswith(".gguf") for n in lower_names):
        return "gguf"
    if any(n.endswith(".safetensors") for n in lower_names):
        return "safetensors"
    if any(n.endswith(".basalt") for n in lower_names):
        return "basalt"
    if any(n.endswith(".ninfer") for n in lower_names):
        return "ninfer"
    if any(n.endswith(".exl3") for n in lower_names):
        return "exl3"
    if any(Path(n).name == "config.json" for n in lower_names):
        return "safetensors"
    return "other"


def derive_variant_slug(
    *,
    filename: str | None = None,
    files: list[str] | None = None,
    variant_slug: str | None = None,
) -> str:
    """Derive a safe variant directory segment (e.g. `Q4_K_M`, `UD-Q4_K_XL`, `AWQ-4bit`, `FP8`)."""
    if variant_slug is not None and variant_slug.strip():
        return _validate_slug(variant_slug.strip(), label="variant_slug")

    candidates: list[str] = []
    if filename:
        candidates.append(filename)
    if files:
        candidates.extend(files)

    for raw in candidates:
        name = raw.replace("\\", "/")
        stem = _GGUF_SHARD_RE.sub(r"\1", Path(name).name)
        m = _QUANT_TAG_RE.search(stem)
        if m:
            return _validate_slug(m.group(1), label="variant_slug")
        parent = PurePosixPath(name).parent
        if parent.parts:
            m_dir = _QUANT_TAG_RE.search(parent.name)
            if m_dir:
                return _validate_slug(m_dir.group(1), label="variant_slug")
    return "default"


def resolve_managed_dest_dir(
    models_dir: Path,
    repo_id: str,
    *,
    filename: str | None = None,
    files: list[str] | None = None,
    family_slug: str | None = None,
    variant_slug: str | None = None,
    dest_subdir: str | None = None,
) -> Path:
    """Compute target directory under `data/models/`.

    Uses `data/models/<family>/<format>/<variant>/` for managed downloads, or
    validates explicit `dest_subdir` when provided for backwards compatibility.
    """
    if dest_subdir is not None:
        return _safe_resolve_under(models_dir, dest_subdir)

    family = derive_family_slug(repo_id, family_slug=family_slug)
    fmt = derive_format(filename=filename, files=files)
    variant = derive_variant_slug(filename=filename, files=files, variant_slug=variant_slug)
    rel = f"{family}/{fmt}/{variant}"
    return _safe_resolve_under(models_dir, rel)


def expand_gguf_shards(
    filename: str,
    repo_files: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand a sharded GGUF filename (`-00001-of-0000N.gguf`) into all sibling shards from `repo_files`."""
    safe_target = _validate_rel_path(filename)
    target_posix = safe_target.as_posix()
    by_path: dict[str, dict[str, Any]] = {}
    for entry in repo_files:
        p = entry.get("path")
        if isinstance(p, str) and p:
            by_path[p] = entry

    m = _GGUF_SHARD_RE.match(safe_target.name)
    if not m:
        if target_posix in by_path:
            return [by_path[target_posix]]
        return [{"path": target_posix, "size_bytes": 0, "sha256": None}]

    prefix = m.group(1).lower()
    total_str = m.group(3)
    target_parent = safe_target.parent.as_posix()

    matched_shards: list[tuple[int, dict[str, Any]]] = []
    for path_str, entry in by_path.items():
        try:
            cand = _validate_rel_path(path_str)
        except ValueError:
            continue
        if cand.parent.as_posix() != target_parent:
            continue
        cm = _GGUF_SHARD_RE.match(cand.name)
        if not cm:
            continue
        if cm.group(1).lower() == prefix and cm.group(3) == total_str:
            matched_shards.append((int(cm.group(2)), entry))

    if matched_shards:
        matched_shards.sort(key=lambda pair: pair[0])
        return [entry for _, entry in matched_shards]

    if target_posix in by_path:
        return [by_path[target_posix]]
    return [{"path": target_posix, "size_bytes": 0, "sha256": None}]


def filter_snapshot_files(
    repo_files: list[dict[str, Any]],
    include_patterns: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter repo tree entries by glob patterns (matching relative path or basename)."""
    patterns = include_patterns if include_patterns else list(DEFAULT_SNAPSHOT_PATTERNS)
    selected: list[dict[str, Any]] = []
    for entry in repo_files:
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            continue
        rel = _validate_rel_path(raw_path)
        rel_str = rel.as_posix()
        name = rel.name
        if any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(name, pat) for pat in patterns):
            selected.append(entry)
    return selected


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_sha256(digest: str | None) -> str | None:
    if not digest:
        return None
    val = digest.strip().lower()
    if val.startswith("sha256:"):
        val = val[7:].strip()
    return val or None


def _is_hf_xet_active() -> bool:
    """Return whether Xet transport is active for downloads.

    Chassis streams Hugging Face files via its custom resumable `httpx` Range downloader
    through `EgressWatchdog` (not `hf_xet`), so this honestly reports `False`.
    """
    return False


@dataclass
class DownloadResult:
    repo_id: str
    filename: str
    dest_path: Path
    size_bytes: int
    sha256: str
    xet_enabled: bool = False


@dataclass
class DownloadJob:
    job_id: str
    repo_id: str
    status: str = "queued"  # queued | downloading | completed | cancelled | failed
    files: list[dict[str, Any]] = field(default_factory=list)
    bytes_downloaded: int = 0
    total_bytes: int = 0
    dest_dir: str | None = None
    family_slug: str | None = None
    variant_slug: str | None = None
    filename: str | None = None
    include_patterns: list[str] | None = None
    expected_sha256: str | None = None
    error: str | None = None
    created_at: str = field(default_factory=_utcnow_iso)
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "repo_id": self.repo_id,
            "status": self.status,
            "files": self.files,
            "bytes_downloaded": self.bytes_downloaded,
            "total_bytes": self.total_bytes,
            "dest_dir": self.dest_dir,
            "family_slug": self.family_slug,
            "variant_slug": self.variant_slug,
            "filename": self.filename,
            "include_patterns": self.include_patterns,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


def load_starter_models(
    *,
    max_vram_mib: int | None = None,
    max_ram_mib: int | None = None,
    selected_engines: list[str] | None = None,
    include_upcoming: bool = True,
) -> list[dict[str, Any]]:
    """Load the versioned VRAM-tiered starter_models.json catalog, optionally filtered by hardware/engines."""
    data = read_json(STARTER_MODELS_PATH)
    models: list[dict[str, Any]] = list(data.get("models", []))
    engine_set = set(selected_engines) if selected_engines else None

    filtered: list[dict[str, Any]] = []
    for entry in models:
        if not include_upcoming and not str(entry.get("hf_repo") or "").strip():
            continue
        if max_vram_mib is not None:
            min_vram = int(entry.get("min_vram_mib", 0))
            if min_vram > max_vram_mib:
                continue
        if max_ram_mib is not None:
            min_ram = int(entry.get("min_ram_mib", 0))
            if min_ram > max_ram_mib:
                continue
        if engine_set is not None:
            rec_engines = entry.get("recommended_engines") or []
            if rec_engines and not (engine_set & set(rec_engines)):
                continue
        filtered.append(entry)
    return filtered


class HuggingFaceClient:
    """Searches HF Hub and downloads artifacts with optional HF_TOKEN, Range resume, and EgressWatchdog."""

    def __init__(
        self,
        workspace: Workspace,
        secrets: SecretsStore,
        *,
        proxy_url: str | None = None,
        api_base_url: str = "https://huggingface.co",
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.workspace = workspace
        self.secrets = secrets
        self.proxy_url = proxy_url
        self.api_base_url = api_base_url.rstrip("/")
        self.on_progress = on_progress
        self._dest_locks: dict[Path, asyncio.Lock] = {}

    def _get_dest_lock(self, dest_path: Path) -> asyncio.Lock:
        key = dest_path.resolve()
        lock = self._dest_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._dest_locks[key] = lock
        return lock

    def get_token(self) -> str | None:
        return self.secrets.get_secret("HF_TOKEN")

    def save_token(self, token: str) -> None:
        self.secrets.set_secret("HF_TOKEN", token.strip())

    def has_token(self) -> bool:
        return bool(self.get_token())

    def _headers(self) -> dict[str, str]:
        token = self.get_token()
        if token:
            return {"Authorization": f"Bearer {token}"}
        return {}

    async def search_models(
        self,
        query: str,
        *,
        limit: int = 20,
        filter_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "search": query,
            "limit": max(1, min(limit, 100)),
            "sort": "downloads",
            "direction": "-1",
        }
        if filter_tag:
            params["filter"] = filter_tag
        async with httpx.AsyncClient(
            proxy=self.proxy_url,
            headers=self._headers(),
            timeout=20.0,
        ) as client:
            resp = await client.get(f"{self.api_base_url}/api/models", params=params)
            resp.raise_for_status()
            items = resp.json()
        return [
            {
                "repo_id": item.get("id") or item.get("modelId"),
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "gated": bool(item.get("gated", False)),
                "tags": item.get("tags", []),
            }
            for item in items
            if isinstance(item, dict)
        ]

    async def list_repo_files(
        self,
        repo_id: str,
        *,
        recursive: bool = True,
    ) -> list[dict[str, Any]]:
        safe_repo = _validate_repo_id(repo_id)
        params = {"recursive": "true"} if recursive else None
        async with httpx.AsyncClient(
            proxy=self.proxy_url,
            headers=self._headers(),
            timeout=20.0,
        ) as client:
            resp = await client.get(
                f"{self.api_base_url}/api/models/{safe_repo}/tree/main",
                params=params,
            )
            resp.raise_for_status()
            entries = resp.json()
        files: list[dict[str, Any]] = []
        for item in entries:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            path_val = item.get("path")
            if not isinstance(path_val, str) or not path_val:
                continue
            lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
            files.append(
                {
                    "path": path_val,
                    "size_bytes": int(lfs.get("size") or item.get("size") or 0),
                    "sha256": lfs.get("oid"),
                }
            )
        return files

    async def _download_single_file(
        self,
        repo_id: str,
        filename: str,
        dest_dir: Path,
        *,
        preserve_relpath: bool = False,
        expected_sha256: str | None = None,
        expected_size: int = 0,
        on_file_progress: Callable[[int, int], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> DownloadResult:
        """Download a single file with HTTP Range `.part` resume, full-file SHA-256 check, and atomic rename."""
        safe_repo = _validate_repo_id(repo_id)
        safe_rel = _validate_rel_path(filename)
        rel_for_dest = safe_rel.as_posix() if preserve_relpath else safe_rel.name
        dest_path = _safe_resolve_under(dest_dir, rel_for_dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.name}.part"
        norm_expected_sha = _normalize_sha256(expected_sha256)

        url = f"{self.api_base_url}/{safe_repo}/resolve/main/{safe_rel.as_posix()}"

        async with self._get_dest_lock(dest_path):
            # Skip already-verified destination file on retry
            if dest_path.is_file() and norm_expected_sha:
                existing_dest_sha = await asyncio.to_thread(_compute_file_sha256, dest_path)
                if existing_dest_sha.lower() == norm_expected_sha:
                    final_size = dest_path.stat().st_size
                    if on_file_progress is not None:
                        await on_file_progress(final_size, max(expected_size, final_size))
                    return DownloadResult(
                        repo_id=safe_repo,
                        filename=safe_rel.as_posix(),
                        dest_path=dest_path,
                        size_bytes=final_size,
                        sha256=existing_dest_sha,
                        xet_enabled=_is_hf_xet_active(),
                    )

            total_bytes = expected_size
            for attempt in range(2):
                headers = self._headers()
                existing_size = tmp_path.stat().st_size if (attempt == 0 and tmp_path.is_file()) else 0
                if existing_size > 0:
                    headers["Range"] = f"bytes={existing_size}-"

                restart_from_zero = False
                downloaded = 0

                async with (
                    httpx.AsyncClient(
                        proxy=self.proxy_url,
                        headers=headers,
                        follow_redirects=True,
                        timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0),
                    ) as client,
                    client.stream("GET", url) as resp,
                ):
                    if resp.status_code == 416 and existing_size > 0:
                        content_range = resp.headers.get("content-range", "")
                        cr_match = re.search(r"bytes\s+\*/(\d+)", content_range, re.IGNORECASE)
                        if cr_match:
                            remote_total = int(cr_match.group(1))
                            if remote_total == existing_size:
                                downloaded = existing_size
                                total_bytes = remote_total
                            else:
                                restart_from_zero = True
                        elif norm_expected_sha and expected_size > 0 and existing_size == expected_size:
                            downloaded = existing_size
                            total_bytes = expected_size
                        else:
                            restart_from_zero = True
                    else:
                        resp.raise_for_status()
                        if resp.status_code == 206 and existing_size > 0:
                            content_range = resp.headers.get("content-range", "")
                            cr_match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
                            if not cr_match or int(cr_match.group(1)) != existing_size:
                                restart_from_zero = True
                            else:
                                mode = "ab"
                                downloaded = existing_size
                                if cr_match.group(3) != "*":
                                    total_bytes = int(cr_match.group(3))
                                else:
                                    cl = int(resp.headers.get("content-length") or 0)
                                    if cl > 0:
                                        total_bytes = existing_size + cl
                        else:
                            mode = "wb"
                            downloaded = 0
                            cl = int(resp.headers.get("content-length") or 0)
                            if cl > 0:
                                total_bytes = cl

                        if not restart_from_zero:
                            with tmp_path.open(mode) as fh:
                                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                                    if cancel_event is not None and cancel_event.is_set():
                                        raise asyncio.CancelledError("Download cancelled")
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    downloaded += len(chunk)
                                    if on_file_progress is not None:
                                        await on_file_progress(downloaded, total_bytes)
                                    elif self.on_progress is not None:
                                        await self.on_progress(
                                            {
                                                "type": "download_progress",
                                                "repo_id": safe_repo,
                                                "filename": safe_rel.as_posix(),
                                                "downloaded_bytes": downloaded,
                                                "total_bytes": total_bytes,
                                            }
                                        )

                if restart_from_zero:
                    tmp_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
                    raise RuntimeError(
                        f"Failed to restart download cleanly for {safe_repo}/{safe_rel.as_posix()}"
                    )
                break

            if not tmp_path.is_file():
                raise FileNotFoundError(f"Expected partial download file missing: {tmp_path}")

            actual_sha = await asyncio.to_thread(_compute_file_sha256, tmp_path)
            if norm_expected_sha and actual_sha.lower() != norm_expected_sha:
                tmp_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {safe_repo}/{safe_rel.as_posix()}: "
                    f"expected {norm_expected_sha}, got {actual_sha}"
                )

            os.replace(tmp_path, dest_path)
            final_size = dest_path.stat().st_size
            if on_file_progress is not None:
                await on_file_progress(final_size, max(total_bytes, final_size))

            return DownloadResult(
                repo_id=safe_repo,
                filename=safe_rel.as_posix(),
                dest_path=dest_path,
                size_bytes=final_size,
                sha256=actual_sha,
                xet_enabled=_is_hf_xet_active(),
            )

    async def download_file(
        self,
        repo_id: str,
        filename: str,
        *,
        dest_subdir: str | None = None,
        family_slug: str | None = None,
        variant_slug: str | None = None,
        expected_sha256: str | None = None,
    ) -> DownloadResult:
        """Download a single file from HF Hub (via EgressWatchdog when set), resume `.part`, and verify SHA-256."""
        self.workspace.ensure_layout()
        safe_repo = _validate_repo_id(repo_id)
        safe_rel = _validate_rel_path(filename)
        os.environ["HF_HOME"] = str(self.workspace.hf_cache_dir)
        os.environ["HF_HUB_CACHE"] = str(self.workspace.hf_cache_dir / "hub")

        target_dir = resolve_managed_dest_dir(
            self.workspace.models_dir,
            safe_repo,
            filename=safe_rel.as_posix(),
            family_slug=family_slug,
            variant_slug=variant_slug,
            dest_subdir=dest_subdir,
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        return await self._download_single_file(
            safe_repo,
            safe_rel.as_posix(),
            target_dir,
            preserve_relpath=False,
            expected_sha256=expected_sha256,
        )

    async def download_snapshot(
        self,
        repo_id: str,
        *,
        filename: str | None = None,
        include_patterns: list[str] | None = None,
        family_slug: str | None = None,
        variant_slug: str | None = None,
        expected_sha256: str | None = None,
        on_progress: ProgressCallback | None = None,
        on_plan: Callable[[Path, list[dict[str, Any]], int], Awaitable[None]] | None = None,
        on_file_complete: Callable[[int, DownloadResult], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[Path, list[DownloadResult]]:
        """Download a composite sharded GGUF or multi-file repo snapshot into `data/models/<family>/<format>/<variant>/`."""
        self.workspace.ensure_layout()
        safe_repo = _validate_repo_id(repo_id)
        os.environ["HF_HOME"] = str(self.workspace.hf_cache_dir)
        os.environ["HF_HUB_CACHE"] = str(self.workspace.hf_cache_dir / "hub")

        repo_files: list[dict[str, Any]] = []
        try:
            repo_files = await self.list_repo_files(safe_repo, recursive=True)
        except httpx.HTTPError:
            if not filename:
                raise

        if filename:
            _validate_rel_path(filename)
            targets = expand_gguf_shards(filename, repo_files)
            preserve_relpath = False
        else:
            targets = filter_snapshot_files(repo_files, include_patterns=include_patterns)
            if not targets:
                raise ValueError(
                    f"No files matched patterns {include_patterns or list(DEFAULT_SNAPSHOT_PATTERNS)} in {safe_repo}"
                )
            preserve_relpath = True

        target_paths = [t["path"] for t in targets]
        dest_dir = resolve_managed_dest_dir(
            self.workspace.models_dir,
            safe_repo,
            filename=filename,
            files=target_paths,
            family_slug=family_slug,
            variant_slug=variant_slug,
        )
        dest_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = sum(int(t.get("size_bytes") or 0) for t in targets)
        completed_bytes = 0
        results: list[DownloadResult] = []
        cb = on_progress or self.on_progress

        if on_plan is not None:
            await on_plan(dest_dir, targets, total_bytes)

        for idx, entry in enumerate(targets):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Download cancelled")
            fpath = entry["path"]
            fsha = expected_sha256 if (len(targets) == 1 and expected_sha256) else entry.get("sha256")
            fsize = int(entry.get("size_bytes") or 0)

            async def _report(
                file_done: int,
                file_total: int,
                _fpath: str = fpath,
                _base: int = completed_bytes,
                _idx: int = idx,
            ) -> None:
                if cb is not None:
                    await cb(
                        {
                            "type": "download_progress",
                            "repo_id": safe_repo,
                            "filename": _fpath,
                            "file_index": _idx,
                            "file_count": len(targets),
                            "file_downloaded_bytes": file_done,
                            "file_total_bytes": file_total,
                            "downloaded_bytes": _base + file_done,
                            "total_bytes": max(total_bytes, _base + file_total),
                        }
                    )

            res = await self._download_single_file(
                safe_repo,
                fpath,
                dest_dir,
                preserve_relpath=preserve_relpath,
                expected_sha256=fsha,
                expected_size=fsize,
                on_file_progress=_report,
                cancel_event=cancel_event,
            )
            completed_bytes += res.size_bytes
            results.append(res)
            if on_file_complete is not None:
                await on_file_complete(idx, res)

        return dest_dir, results


class DownloadJobManager:
    """In-memory async background download job manager with progress broadcasts and cancellation."""

    def __init__(
        self,
        hf_client: HuggingFaceClient,
        *,
        on_complete: Callable[[DownloadJob], Awaitable[None]] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.hf_client = hf_client
        self.on_complete = on_complete
        self.on_progress = on_progress or hf_client.on_progress
        self._jobs: dict[str, DownloadJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._last_emit: dict[str, float] = {}

    def submit(
        self,
        *,
        repo_id: str,
        filename: str | None = None,
        include_patterns: list[str] | None = None,
        family_slug: str | None = None,
        variant_slug: str | None = None,
        expected_sha256: str | None = None,
    ) -> DownloadJob:
        """Validate inputs synchronously, enqueue a background download job, and return it."""
        safe_repo = _validate_repo_id(repo_id)
        safe_filename = _validate_rel_path(filename).as_posix() if filename else None
        if family_slug is not None and family_slug.strip():
            family_slug = _validate_slug(family_slug.strip().lower(), label="family_slug")
        if variant_slug is not None and variant_slug.strip():
            variant_slug = _validate_slug(variant_slug.strip(), label="variant_slug")

        job_id = uuid.uuid4().hex[:12]
        job = DownloadJob(
            job_id=job_id,
            repo_id=safe_repo,
            status="queued",
            filename=safe_filename,
            include_patterns=list(include_patterns) if include_patterns else None,
            family_slug=family_slug,
            variant_slug=variant_slug,
            expected_sha256=expected_sha256,
        )
        cancel_event = asyncio.Event()
        self._jobs[job_id] = job
        self._cancel_events[job_id] = cancel_event
        task = asyncio.create_task(self._run_job(job, cancel_event))
        self._tasks[job_id] = task
        return job

    def list_jobs(self) -> list[DownloadJob]:
        return list(self._jobs.values())

    def get_job(self, job_id: str) -> DownloadJob | None:
        return self._jobs.get(job_id)

    async def cancel_or_remove(self, job_id: str) -> tuple[DownloadJob, bool] | None:
        """Cancel an active job (keeping its cancelled record) or remove a finished job.

        Returns `(job, was_cancelled)` or `None` if `job_id` does not exist.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return None

        task = self._tasks.get(job_id)
        cancel_event = self._cancel_events.get(job_id)
        if job.status in {"queued", "downloading"} and task is not None and not task.done():
            if cancel_event is not None:
                cancel_event.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            if job.status != "cancelled":
                job.status = "cancelled"
                job.finished_at = _utcnow_iso()
            await self._emit_status(job)
            return job, True

        self._jobs.pop(job_id, None)
        self._tasks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        self._last_emit.pop(job_id, None)
        return job, False

    async def _emit_status(self, job: DownloadJob, *, force: bool = False) -> None:
        if self.on_progress is None:
            return
        is_terminal = job.status in {"completed", "failed", "cancelled"}
        now = time.monotonic()
        if not force and not is_terminal:
            last = self._last_emit.get(job.job_id, 0.0)
            if now - last < 0.25:
                return
        self._last_emit[job.job_id] = now
        with contextlib.suppress(Exception):
            await self.on_progress(
                {
                    "type": "download_progress",
                    "job_id": job.job_id,
                    "repo_id": job.repo_id,
                    "status": job.status,
                    "bytes_downloaded": job.bytes_downloaded,
                    "total_bytes": job.total_bytes,
                    "dest_dir": job.dest_dir,
                    "error": job.error,
                }
            )

    async def _run_job(self, job: DownloadJob, cancel_event: asyncio.Event) -> None:
        job.status = "downloading"
        await self._emit_status(job)

        async def _on_plan(dest_dir: Path, targets: list[dict[str, Any]], total_bytes: int) -> None:
            job.dest_dir = str(dest_dir)
            job.total_bytes = total_bytes
            job.files = [
                {
                    "path": t["path"],
                    "size_bytes": int(t.get("size_bytes") or 0),
                    "downloaded_bytes": 0,
                    "sha256": t.get("sha256"),
                    "dest_path": None,
                    "status": "queued",
                }
                for t in targets
            ]
            await self._emit_status(job)

        async def _on_progress(event: dict[str, Any]) -> None:
            idx = event.get("file_index")
            if isinstance(idx, int) and 0 <= idx < len(job.files):
                rec = job.files[idx]
                if rec["status"] == "queued":
                    rec["status"] = "downloading"
                file_done = int(event.get("file_downloaded_bytes") or 0)
                file_total = int(event.get("file_total_bytes") or 0)
                rec["downloaded_bytes"] = file_done
                if file_total > rec["size_bytes"]:
                    rec["size_bytes"] = file_total
            job.bytes_downloaded = int(event.get("downloaded_bytes") or job.bytes_downloaded)
            ev_total = int(event.get("total_bytes") or 0)
            if ev_total > job.total_bytes:
                job.total_bytes = ev_total
            await self._emit_status(job)

        async def _on_file_complete(idx: int, res: DownloadResult) -> None:
            if 0 <= idx < len(job.files):
                rec = job.files[idx]
                rec["downloaded_bytes"] = res.size_bytes
                rec["size_bytes"] = res.size_bytes
                rec["sha256"] = res.sha256
                rec["dest_path"] = str(res.dest_path)
                rec["status"] = "completed"
            job.bytes_downloaded = sum(int(f["downloaded_bytes"]) for f in job.files)

        try:
            dest_dir, results = await self.hf_client.download_snapshot(
                job.repo_id,
                filename=job.filename,
                include_patterns=job.include_patterns,
                family_slug=job.family_slug,
                variant_slug=job.variant_slug,
                expected_sha256=job.expected_sha256,
                on_progress=_on_progress,
                on_plan=_on_plan,
                on_file_complete=_on_file_complete,
                cancel_event=cancel_event,
            )
            completed_bytes = sum(r.size_bytes for r in results)
            job.dest_dir = str(dest_dir)
            job.bytes_downloaded = completed_bytes
            job.total_bytes = max(job.total_bytes, completed_bytes)
            job.status = "completed"
            job.finished_at = _utcnow_iso()
            if self.on_complete is not None:
                await self.on_complete(job)
            await self._emit_status(job)
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.finished_at = _utcnow_iso()
            await self._emit_status(job)
            raise
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = _utcnow_iso()
            await self._emit_status(job)
