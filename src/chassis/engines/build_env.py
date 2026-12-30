"""Standalone build/release/CUDA/RPATH utilities extracted from provisioner."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chassis.core.models import HardwareProfile
from chassis.updates.fetcher import sanitize_pkg_segment

__all__ = [
    "_SHA256_HEX_RE",
    "_apply_cuda_build_env",
    "_apply_proxy_env",
    "_derive_cuda_architectures",
    "_discover_cuda_toolchain",
    "_find_built_binary",
    "_git_short_sha",
    "_match_release_asset",
    "_parse_checksum_text",
    "_patch_staged_rpath",
    "_platform_key_candidates",
    "_probe_installed_pkg_version",
    "_resolve_release_asset_sha256",
    "_run_logged_cmd",
]


def _prov():  # type: ignore[no-untyped-def]
    import chassis.engines.provisioner as _prov

    return _prov


async def _run_logged_cmd(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Run a subprocess asynchronously and stream stdout/stderr lines to `on_log`."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line:
            tail.append(line)
            if len(tail) > 20:
                tail.pop(0)
            if on_log is not None:
                on_log(line)
    rc = await proc.wait()
    return rc, "\n".join(tail)


_SHA256_HEX_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def _platform_key_candidates(hw: HardwareProfile | None) -> list[str]:
    prov = _prov()
    os_key = "windows" if prov.os.name == "nt" else "linux"
    machine = prov._platform.machine().lower()
    arch_key = "arm64" if machine in {"arm64", "aarch64"} else "amd64"
    has_gpu = bool(hw and hw.gpus)
    keys: list[str] = []
    if has_gpu:
        cuda_ver = str(getattr(hw, "cuda_version", "") or "").strip()
        cuda_major = cuda_ver.split(".", 1)[0] if cuda_ver else ""
        if cuda_major == "13":
            keys.extend([
                f"{os_key}-cuda13-{arch_key}",
                f"{os_key}-cuda13",
            ])
        keys.extend([
            f"{os_key}-cuda12-{arch_key}",
            f"{os_key}-cuda12",
            f"{os_key}-cuda-{arch_key}",
            f"{os_key}-cuda",
        ])
    keys.append(f"{os_key}-{arch_key}")
    keys.append(os_key)
    return keys


def _match_release_asset(
    assets: list[dict[str, Any]],
    asset_patterns: dict[str, str],
    hw: HardwareProfile | None,
) -> dict[str, Any] | None:
    if not assets or not asset_patterns:
        return None
    for key in _platform_key_candidates(hw):
        pattern = asset_patterns.get(key)
        if not pattern:
            continue
        pat_low = pattern.lower()
        for asset in assets:
            name = str(asset.get("name") or "")
            if name and fnmatch.fnmatch(name.lower(), pat_low):
                return asset
    return None


def _parse_checksum_text(text: str, asset_name: str) -> str | None:
    target = asset_name.lower()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        low = line.lower()
        if target in low:
            m = _SHA256_HEX_RE.search(line)
            if m:
                return m.group(1).lower()
    if len(lines) == 1:
        m = _SHA256_HEX_RE.search(lines[0])
        if m:
            return m.group(1).lower()
    return None


async def _resolve_release_asset_sha256(
    asset: dict[str, Any],
    assets: list[dict[str, Any]],
    *,
    proxy_url: str | None = None,
) -> str | None:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.lower().startswith("sha256:"):
        candidate = digest.split(":", 1)[1].strip()
        if len(candidate) == 64 and all(c in "0123456789abcdefABCDEF" for c in candidate):
            return candidate.lower()

    asset_name = str(asset.get("name") or "")
    checksum_asset = next(
        (
            a
            for a in assets
            if isinstance(a.get("name"), str)
            and a.get("url")
            and (
                a["name"].lower() == f"{asset_name.lower()}.sha256"
                or a["name"].lower() in {"checksums.txt", "sha256sums", "sha256sums.txt"}
                or a["name"].lower().endswith("checksums.txt")
                or ("sha256" in a["name"].lower() and a["name"].lower().endswith((".txt", ".sha256")))
            )
        ),
        None,
    )
    if checksum_asset is None:
        return None
    async with _prov().httpx.AsyncClient(proxy=proxy_url, follow_redirects=True, timeout=20.0) as client:
        resp = await client.get(str(checksum_asset["url"]))
        resp.raise_for_status()
        return _parse_checksum_text(resp.text, asset_name)


def _find_built_binary(search_roots: list[Path], binary_names: list[str]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        for name in binary_names:
            direct = root / name
            if direct.is_file():
                return direct.resolve()
        for name in binary_names:
            for candidate in root.rglob(name):
                if candidate.is_file() and (os.access(candidate, os.X_OK) or name.endswith(".py")):
                    return candidate.resolve()
    return None


def _derive_cuda_architectures(hw: HardwareProfile | None, override: str | None = None) -> str:
    if override:
        return override
    if hw and hw.gpus:
        arches = sorted({f"{g.sm_major}{g.sm_minor}" for g in hw.gpus if g.sm_major > 0})
        if arches:
            return ";".join(arches)
    return "native"


def _discover_cuda_toolchain(env: dict[str, str]) -> tuple[str | None, Path | None]:
    """Locate nvcc (PATH, standard dirs, or ~/cuda*/bin/nvcc) and its sibling lib64 directory."""
    nvcc_candidate = env.get("NVCC") or shutil.which("nvcc")
    if not nvcc_candidate:
        for probe in [
            Path("/usr/local/cuda/bin/nvcc"),
            Path("/opt/cuda/bin/nvcc"),
            *sorted(Path.home().glob("cuda*/bin/nvcc"), reverse=True),
        ]:
            if probe.is_file() and os.access(probe, os.X_OK):
                nvcc_candidate = str(probe)
                break
    if not nvcc_candidate:
        return None, None
    cuda_lib64 = Path(nvcc_candidate).resolve().parent.parent / "lib64"
    return nvcc_candidate, (cuda_lib64 if cuda_lib64.is_dir() else None)


def _apply_cuda_build_env(env: dict[str, str], nvcc_path: str | None, cuda_lib64: Path | None) -> dict[str, str]:
    out = dict(env)
    if nvcc_path:
        out.setdefault("NVCC", nvcc_path)
    if cuda_lib64 is not None and cuda_lib64.is_dir():
        for var in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
            prev = out.get(var, "")
            parts = [p for p in prev.split(os.pathsep) if p]
            if str(cuda_lib64) not in parts:
                out[var] = os.pathsep.join([str(cuda_lib64), *parts])
        rpath_flags = f"-Wl,-rpath,$ORIGIN -Wl,-rpath,{cuda_lib64}"
        prev_ld = out.get("LDFLAGS", "")
        if str(cuda_lib64) not in prev_ld:
            out["LDFLAGS"] = f"{rpath_flags} {prev_ld}".strip()
    return out


async def _patch_staged_rpath(
    install_dir: Path,
    staged_bin: Path,
    cuda_lib64: Path | None,
    *,
    env: dict[str, str],
) -> None:
    """Ensure staged Linux ELF binaries/libs resolve colocated $ORIGIN and local CUDA lib64."""
    if os.name != "posix":
        return
    patchelf_bin = shutil.which("patchelf")
    if not patchelf_bin:
        return
    rpath_parts = ["$ORIGIN"]
    if cuda_lib64 is not None and cuda_lib64.is_dir():
        rpath_parts.append(str(cuda_lib64))
    rpath_val = ":".join(rpath_parts)
    for candidate in [staged_bin, *install_dir.glob("*.so*")]:
        if candidate.is_file() and not candidate.is_symlink():
            await _run_logged_cmd([patchelf_bin, "--set-rpath", rpath_val, str(candidate)], env=env)


def _apply_proxy_env(base_env: dict[str, str], proxy_url: str | None) -> dict[str, str]:
    env = dict(base_env)
    if proxy_url:
        env["HTTP_PROXY"] = proxy_url
        env["HTTPS_PROXY"] = proxy_url
        env["http_proxy"] = proxy_url
        env["https_proxy"] = proxy_url
    return env


async def _git_short_sha(git_bin: str, repo_dir: Path) -> str:
    proc = await asyncio.create_subprocess_exec(
        git_bin,
        "-C",
        str(repo_dir),
        "rev-parse",
        "--short",
        "HEAD",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    sha = out.decode("utf-8", errors="ignore").strip()
    return sanitize_pkg_segment(f"git-{sha}") if sha else "local"


async def _probe_installed_pkg_version(
    venv_python: Path,
    packages: list[str],
    *,
    env: dict[str, str],
) -> str:
    """Resolve the installed version of the primary package in a uv venv, or UTC timestamp fallback."""
    for spec in packages:
        # Extract PEP 508 distribution name before extras/version specifiers (e.g. "vllm>=0.6" -> "vllm")
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)", spec)
        if not m:
            continue
        dist_name = m.group(1)
        try:
            proc = await asyncio.create_subprocess_exec(
                str(venv_python),
                "-c",
                "import importlib.metadata, sys; print(importlib.metadata.version(sys.argv[1]))",
                dist_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
            out, _ = await proc.communicate()
            if proc.returncode == 0:
                ver = out.decode("utf-8", errors="ignore").strip()
                if ver:
                    return sanitize_pkg_segment(f"v{ver}" if not ver.startswith("v") else ver)
        except OSError:
            continue
    return sanitize_pkg_segment(datetime.now(UTC).strftime("v%Y%m%d-%H%M%S"))
