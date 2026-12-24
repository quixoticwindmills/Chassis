"""Upstream release metadata fetcher and SHA-256-verified staged binary installer."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from chassis.core.workspace import Workspace

DEFAULT_COMPONENT_REPOS: dict[str, str] = {
    "llama-swap": "mostlygeek/llama-swap",
    "llama.cpp:baseline": "ggml-org/llama.cpp",
    "llama.cpp:llamAmpere": "JakeATX/llamAmpere",
    "strata:baseline": "niko1221/strata",
    "strata:basalt": "jesdga95/basalt",
    "strata:basalt-ampere": "dunkman/Basalt-Ampere",
}

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass
class ReleaseInfo:
    component: str
    repo: str
    version: str
    release_notes: str
    assets: list[dict[str, Any]]


@dataclass
class StagedCandidate:
    component: str
    version: str
    platform: str
    asset: str
    url: str
    sha256: str
    install_dir: str  # relative to CHASSIS_HOME
    binary_relpath: str
    binary_path: Path


def sanitize_pkg_segment(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name.strip()).strip("_") or "pkg"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_root / member.name).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Unsafe tar member path escapes target dir: {member.name!r}") from exc
        tf.extractall(dest_root, filter="data")


def _safe_extract_zip(archive: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            target = (dest_root / info.filename).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Unsafe zip member path escapes target dir: {info.filename!r}") from exc
        zf.extractall(dest_root)


async def fetch_github_release(
    component: str,
    *,
    repo: str | None = None,
    tag: str | None = None,
    proxy_url: str | None = None,
    api_base_url: str = "https://api.github.com",
) -> ReleaseInfo:
    """Fetch upstream GitHub release notes and asset metadata."""
    resolved_repo = repo or DEFAULT_COMPONENT_REPOS.get(component)
    if not resolved_repo:
        raise ValueError(f"No upstream repository configured for component {component!r}")

    endpoint = (
        f"{api_base_url.rstrip('/')}/repos/{resolved_repo}/releases/tags/{tag}"
        if tag
        else f"{api_base_url.rstrip('/')}/repos/{resolved_repo}/releases/latest"
    )
    async with httpx.AsyncClient(
        proxy=proxy_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "chassis-updater"},
        timeout=20.0,
    ) as client:
        resp = await client.get(endpoint)
        resp.raise_for_status()
        data = resp.json()

    return ReleaseInfo(
        component=component,
        repo=resolved_repo,
        version=str(data.get("tag_name") or tag or "unknown"),
        release_notes=str(data.get("body") or ""),
        assets=[
            {
                "name": a.get("name"),
                "url": a.get("browser_download_url"),
                "size": a.get("size"),
            }
            for a in data.get("assets", [])
            if isinstance(a, dict)
        ],
    )


async def stage_candidate_binary(
    *,
    workspace: Workspace,
    component: str,
    version: str,
    source: str | Path,
    binary_relpath: str,
    expected_sha256: str | None = None,
    platform_label: str = "linux-amd64",
    proxy_url: str | None = None,
) -> StagedCandidate:
    """Download/verify and extract a candidate binary into `data/bin/pkg/<comp>/<ver>/` without promoting."""
    workspace.ensure_layout()
    comp_seg = sanitize_pkg_segment(component)
    ver_seg = sanitize_pkg_segment(version)
    install_rel = f"data/bin/pkg/{comp_seg}/{ver_seg}"
    install_dir = (workspace.root / install_rel).resolve()

    staging_tmp = workspace.cache_dir / f"stage_{comp_seg}_{ver_seg}"
    if staging_tmp.exists():
        shutil.rmtree(staging_tmp)
    staging_tmp.mkdir(parents=True, exist_ok=True)

    source_str = str(source)
    is_url = source_str.startswith("http://") or source_str.startswith("https://")
    asset_name = Path(source_str.split("?", 1)[0]).name or Path(binary_relpath).name
    downloaded_file = staging_tmp / asset_name

    try:
        if is_url:
            async with httpx.AsyncClient(
                proxy=proxy_url, follow_redirects=True, timeout=60.0
            ) as client, client.stream("GET", source_str) as resp:
                resp.raise_for_status()
                with downloaded_file.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=512 * 1024):
                        fh.write(chunk)
        else:
            local_src = Path(source).expanduser().resolve()
            if not local_src.is_file():
                raise FileNotFoundError(f"Candidate binary/archive not found: {local_src}")
            shutil.copy2(local_src, downloaded_file)

        actual_sha = _sha256_file(downloaded_file)
        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for staged {component}@{version}: "
                f"expected {expected_sha256}, got {actual_sha}"
            )

        if install_dir.exists():
            shutil.rmtree(install_dir)
        install_dir.mkdir(parents=True, exist_ok=True)

        low = asset_name.lower()
        if low.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar")):
            _safe_extract_tar(downloaded_file, install_dir)
        elif low.endswith(".zip"):
            _safe_extract_zip(downloaded_file, install_dir)
        else:
            dest_bin = (install_dir / binary_relpath).resolve()
            dest_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded_file, dest_bin)

        binary_path = (install_dir / binary_relpath).resolve()
        if not binary_path.is_file():
            raise FileNotFoundError(
                f"Expected binary {binary_relpath!r} not found after staging into {install_dir}"
            )
        if os.name == "posix":
            binary_path.chmod(binary_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        return StagedCandidate(
            component=component,
            version=version,
            platform=platform_label,
            asset=asset_name,
            url=source_str,
            sha256=actual_sha,
            install_dir=install_rel,
            binary_relpath=binary_relpath,
            binary_path=binary_path,
        )
    finally:
        shutil.rmtree(staging_tmp, ignore_errors=True)
