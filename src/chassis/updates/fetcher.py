"""Upstream release metadata fetcher and SHA-256-verified staged binary installer."""

from __future__ import annotations

import os
import shutil
import stat
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import httpx

from chassis.core.hashing import sha256_file
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.workspace import Workspace
from chassis.engines.registry import EngineRegistry, build_registry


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
    # Component IDs use `family:variant` (e.g. `llama.cpp:baseline` -> `llama.cpp_baseline`).
    normalized = name.replace(":", "_") if isinstance(name, str) else name
    return validate_safe_segment(normalized, field_name="package segment", allow_dot_inside=True)


def _validate_archive_member_name(name: str, *, kind: str) -> None:
    if "\x00" in name:
        raise ValueError(f"Unsafe {kind} member path contains NUL: {name!r}")
    if name.startswith("/") or name.startswith("\\") or Path(name).is_absolute() or PureWindowsPath(name).is_absolute():
        raise ValueError(f"Unsafe {kind} member path is absolute: {name!r}")
    if ".." in Path(name).parts or ".." in PureWindowsPath(name).parts:
        raise ValueError(f"Unsafe {kind} member path contains traversal: {name!r}")


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            _validate_archive_member_name(member.name, kind="tar")
            target = (dest_root / member.name).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe tar member path escapes target dir: {member.name!r}")
            if member.issym():
                link = member.linkname
                if "\x00" in link or link.startswith("/") or link.startswith("\\") or Path(link).is_absolute() or PureWindowsPath(link).is_absolute():
                    raise ValueError(f"Unsafe tar symlink target: {member.name!r} -> {link!r}")
                link_target = (target.parent / link).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise ValueError(f"Unsafe tar symlink escapes target dir: {member.name!r} -> {link!r}")
            elif member.islnk():
                link = member.linkname
                _validate_archive_member_name(link, kind="tar hardlink")
                link_target = (dest_root / link).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise ValueError(f"Unsafe tar hardlink escapes target dir: {member.name!r} -> {link!r}")
        tf.extractall(dest_root, filter="data")


def _safe_extract_zip(archive: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            _validate_archive_member_name(info.filename, kind="zip")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe zip member path escapes target dir: {info.filename!r}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                link = zf.read(info).decode("utf-8", errors="replace")
                if "\x00" in link or link.startswith("/") or link.startswith("\\") or Path(link).is_absolute() or PureWindowsPath(link).is_absolute():
                    raise ValueError(f"Unsafe zip symlink target: {info.filename!r} -> {link!r}")
                link_target = (target.parent / link).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise ValueError(f"Unsafe zip symlink escapes target dir: {info.filename!r} -> {link!r}")
        zf.extractall(dest_root)


async def fetch_github_release(
    component: str,
    *,
    repo: str | None = None,
    tag: str | None = None,
    proxy_url: str | None = None,
    api_base_url: str = "https://api.github.com",
    registry: EngineRegistry | None = None,
) -> ReleaseInfo:
    """Fetch upstream GitHub release notes and asset metadata."""
    reg = registry or build_registry()
    resolved_repo = repo or reg.get_repo(component)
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

        raw_assets = [a for a in data.get("assets", []) if isinstance(a, dict)]
        # ggml-org/llama.cpp v1.x stable releases publish a `nightly-tag.txt` pointer
        # whose referenced tag holds the prebuilt CUDA/CPU binary archives.
        if (
            tag is None
            and len(raw_assets) == 1
            and str(raw_assets[0].get("name") or "").lower() == "nightly-tag.txt"
            and raw_assets[0].get("browser_download_url")
        ):
            try:
                ptr_resp = await client.get(str(raw_assets[0]["browser_download_url"]), follow_redirects=True)
                ptr_resp.raise_for_status()
                nightly_tag = ptr_resp.text.strip().splitlines()[0].strip()
                if nightly_tag:
                    n_resp = await client.get(
                        f"{api_base_url.rstrip('/')}/repos/{resolved_repo}/releases/tags/{nightly_tag}"
                    )
                    if n_resp.status_code == 200:
                        n_data = n_resp.json()
                        n_assets = [a for a in n_data.get("assets", []) if isinstance(a, dict)]
                        if n_assets:
                            raw_assets = n_assets
            except Exception:
                pass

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
                "digest": a.get("digest"),
            }
            for a in raw_assets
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
    ver_seg = validate_safe_segment(version, field_name="version", allow_dot_inside=True)
    install_rel = f"data/bin/pkg/{comp_seg}/{ver_seg}"
    install_dir = safe_resolve_under(workspace.bin_pkg_dir, comp_seg, ver_seg, allow_self=False)
    # Validate binary_relpath early before creating directories, downloading, or extracting.
    validated_bin_path = safe_resolve_under(install_dir, binary_relpath, allow_self=False)

    staging_tmp = safe_resolve_under(workspace.cache_dir, f"stage_{comp_seg}_{ver_seg}", allow_self=False)
    if staging_tmp.exists():
        shutil.rmtree(staging_tmp)
    staging_tmp.mkdir(parents=True, exist_ok=True)

    source_str = str(source)
    is_url = source_str.startswith("http://") or source_str.startswith("https://")
    asset_name = Path(source_str.split("?", 1)[0]).name or validated_bin_path.name
    downloaded_file = safe_resolve_under(staging_tmp, asset_name, allow_self=False)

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

        actual_sha = sha256_file(downloaded_file)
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
            dest_bin = safe_resolve_under(install_dir, binary_relpath, allow_self=False)
            dest_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded_file, dest_bin)

        binary_path = safe_resolve_under(install_dir, binary_relpath, allow_self=False)
        if not binary_path.is_file():
            # Archives like llama.cpp / llamAmpere often nest binaries under a top-level folder
            # (e.g. `llama-b13735/llama-server` or `build/bin/llama-server`). Locate safely under install_dir.
            target_name = Path(binary_relpath).name
            found_nested: Path | None = None
            for candidate in sorted(install_dir.rglob(target_name)):
                if candidate.is_file():
                    resolved_cand = safe_resolve_under(
                        install_dir, candidate.relative_to(install_dir).as_posix(), allow_self=False
                    )
                    found_nested = resolved_cand
                    break
            if found_nested is None:
                raise FileNotFoundError(
                    f"Expected binary {binary_relpath!r} not found after staging into {install_dir}"
                )
            binary_path = found_nested
            binary_relpath = found_nested.relative_to(install_dir.resolve()).as_posix()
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


async def stage_uv_venv_candidate(
    *,
    workspace: Workspace,
    component: str,
    version: str,
    packages: list[str] | None = None,
    python_version: str = "3.12",
    requirements_file: Path | None = None,
    platform_label: str | None = None,
    proxy_url: str | None = None,
    uv_bin: str | None = None,
) -> StagedCandidate:
    """Create and populate a confined versioned `uv` virtualenv in `data/venvs/<comp>/<ver>/` without promoting."""
    import asyncio

    workspace.ensure_layout()
    comp_seg = sanitize_pkg_segment(component)
    ver_seg = validate_safe_segment(version, field_name="version", allow_dot_inside=True)
    install_rel = f"data/venvs/{comp_seg}/{ver_seg}"
    install_dir = safe_resolve_under(workspace.venvs_dir, comp_seg, ver_seg, allow_self=False)
    binary_relpath = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    resolved_platform = platform_label or ("windows-amd64" if os.name == "nt" else "linux-amd64")

    resolved_uv = uv_bin or shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    if not Path(resolved_uv).is_file():
        raise FileNotFoundError("uv is required to stage a confined Python engine virtualenv")

    env = dict(workspace.uv_env())
    if proxy_url:
        env["HTTP_PROXY"] = proxy_url
        env["HTTPS_PROXY"] = proxy_url
        env["http_proxy"] = proxy_url
        env["https_proxy"] = proxy_url

    if install_dir.exists():
        shutil.rmtree(install_dir)
    install_dir.parent.mkdir(parents=True, exist_ok=True)

    async def _run(argv: list[str], *, cwd: Path | None = None) -> None:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await proc.communicate()
        if proc.returncode != 0:
            tail = (out or b"").decode("utf-8", errors="replace").strip()[-500:]
            raise RuntimeError(f"Command {argv!r} failed (exit {proc.returncode}): {tail}")

    await _run([resolved_uv, "venv", "--python", python_version, str(install_dir)])
    # Keep the venv interpreter path un-dereferenced so pyvenv.cfg stays active, while still
    # validating parent containment under install_dir and symlink target containment.
    import sys

    venv_python = install_dir / binary_relpath
    install_root = install_dir.resolve()
    if not venv_python.parent.resolve().is_relative_to(install_root):
        raise ValueError(
            f"Venv interpreter parent {venv_python.parent} escapes {install_root}"
        )
    if venv_python.is_symlink():
        target = venv_python.resolve()
        allowed_targets = [
            install_root,
            workspace.venvs_dir.resolve(),
            workspace.python_dir.resolve(),
            Path(sys.base_prefix).resolve(),
            Path("/usr"),
            Path("/opt"),
            Path("/bin"),
            Path("/lib"),
        ]
        if not any(target.is_relative_to(root) for root in allowed_targets):
            raise ValueError(
                f"Venv interpreter symlink target {target} escapes allowed Python roots"
            )

    if requirements_file is not None and requirements_file.is_file():
        await _run(
            [resolved_uv, "pip", "install", "--python", str(venv_python), "-r", str(requirements_file)],
            cwd=requirements_file.parent,
        )

    pkg_list = list(packages or [])
    if pkg_list:
        await _run([resolved_uv, "pip", "install", "--python", str(venv_python), *pkg_list])

    if not venv_python.exists():
        raise FileNotFoundError(
            f"Expected venv interpreter {binary_relpath!r} not found after staging into {install_dir}"
        )

    sha = sha256_file(venv_python.resolve())
    return StagedCandidate(
        component=component,
        version=version,
        platform=resolved_platform,
        asset=f"{comp_seg}-{ver_seg}-venv",
        url=f"pypi://{','.join(pkg_list)}" if pkg_list else f"venv://{comp_seg}/{ver_seg}",
        sha256=sha,
        install_dir=install_rel,
        binary_relpath=binary_relpath,
        binary_path=venv_python,
    )
