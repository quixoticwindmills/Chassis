"""Unified CUDA toolkit discovery (lib dirs + nvcc), shared by probe & build_env."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path


def _cuda_version_key(path: Path) -> tuple[int, tuple[int, ...]]:
    """Sort key: unversioned ``cuda`` symlink first, then versioned dirs descending."""
    name = path.parent.parent.name if path.parent.name in {"bin", "lib64"} else path.parent.name
    if name == "cuda":
        return (0, ())
    import re as _re
    m = _re.match(r"cuda-(\d+)(?:\.(\d+))?(?:\.(\d+))?", name)
    if not m:
        return (1, (0, 0, 0))
    parts = tuple(int(g) if g else 0 for g in m.groups())
    return (1, tuple(-v for v in parts))


def _dedup(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def discover_cuda_lib_dirs(
    env: Mapping[str, str] | None = None, *, home: Path | None = None
) -> list[Path]:
    """Existing CUDA ``lib64`` dirs (``bin`` on Windows), highest version first."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    candidates: list[Path] = []
    cuda_path = env.get("CUDA_PATH") or env.get("CUDA_HOME")
    if cuda_path:
        candidates.append(Path(cuda_path) / ("bin" if os.name == "nt" else "lib64"))
    candidates.extend(sorted(Path("/usr/local").glob("cuda*/lib64"), key=_cuda_version_key))
    candidates.append(Path("/opt/cuda/lib64"))
    candidates.extend(sorted(home.glob("cuda*/lib64"), key=_cuda_version_key))
    return _dedup([p for p in candidates if p.is_dir()])


def discover_nvcc_paths(
    env: Mapping[str, str] | None = None, *, home: Path | None = None
) -> list[Path]:
    """Existing ``nvcc`` executables: PATH, CUDA_PATH, system, then home."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    candidates: list[Path] = []
    which = shutil.which("nvcc.exe" if os.name == "nt" else "nvcc", path=env.get("PATH"))
    if which:
        candidates.append(Path(which))
    cuda_path = env.get("CUDA_PATH") or env.get("CUDA_HOME")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc"))
    candidates.extend(sorted(Path("/usr/local").glob("cuda*/bin/" + ("nvcc.exe" if os.name == "nt" else "nvcc")), key=_cuda_version_key))
    candidates.append(Path("/opt/cuda/bin/" + ("nvcc.exe" if os.name == "nt" else "nvcc")))
    candidates.extend(sorted(home.glob("cuda*/bin/" + ("nvcc.exe" if os.name == "nt" else "nvcc")), key=_cuda_version_key))
    return _dedup([p for p in candidates if p.is_file()])
