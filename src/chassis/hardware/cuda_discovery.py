"""Unified CUDA toolkit discovery (lib dirs + nvcc), shared by probe & build_env."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path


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
    candidates.extend(sorted(Path("/usr/local").glob("cuda*/lib64"), reverse=True))
    candidates.append(Path("/opt/cuda/lib64"))
    candidates.extend(sorted(home.glob("cuda*/lib64"), reverse=True))
    return _dedup([p for p in candidates if p.is_dir()])


def discover_nvcc_paths(
    env: Mapping[str, str] | None = None, *, home: Path | None = None
) -> list[Path]:
    """Existing ``nvcc`` executables: PATH, CUDA_PATH, system, then home."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    candidates: list[Path] = []
    which = shutil.which("nvcc", path=env.get("PATH"))
    if which:
        candidates.append(Path(which))
    cuda_path = env.get("CUDA_PATH") or env.get("CUDA_HOME")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin" / "nvcc")
    candidates.extend(sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), reverse=True))
    candidates.append(Path("/opt/cuda/bin/nvcc"))
    candidates.extend(sorted(home.glob("cuda*/bin/nvcc"), reverse=True))
    return _dedup([p for p in candidates if p.is_file()])
