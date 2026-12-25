"""Confined local provisioning runner: uv, git-clone + local builds for router/engines, and status streaming."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from chassis.core.config_store import ConfigStore
from chassis.core.models import ComponentLock, HardwareProfile
from chassis.core.workspace import Workspace
from chassis.updates.fetcher import sanitize_pkg_segment


@dataclass(frozen=True)
class BuildRecipe:
    """Declarative git-clone + local build recipe for a router or inference engine."""

    component_id: str
    repo_url: str
    build_kind: Literal["go", "cmake_cuda", "uv_python", "auto_native"]
    binary_names: tuple[str, ...]
    cuda_arch_override: str | None = None
    cmake_target: str | None = None
    cmake_extra_args: tuple[str, ...] = ()
    notes: str = ""


COMPONENT_BUILD_RECIPES: dict[str, BuildRecipe] = {
    "llama-swap": BuildRecipe(
        component_id="llama-swap",
        repo_url="https://github.com/mostlygeek/llama-swap.git",
        build_kind="go",
        binary_names=("llama-swap",),
        notes="Router proxy (Go local build)",
    ),
    "llama.cpp:baseline": BuildRecipe(
        component_id="llama.cpp:baseline",
        repo_url="https://github.com/ggml-org/llama.cpp.git",
        build_kind="cmake_cuda",
        binary_names=("llama-server",),
        cmake_target="llama-server",
        notes="Official llama.cpp CMake + CUDA build",
    ),
    "llama.cpp:llamAmpere": BuildRecipe(
        component_id="llama.cpp:llamAmpere",
        repo_url="https://github.com/JakeATX/llamAmpere.git",
        build_kind="cmake_cuda",
        binary_names=("llama-server",),
        cuda_arch_override="86",
        cmake_target="llama-server",
        notes="Ampere-tuned llama.cpp fork (sm_86 CMake + CUDA)",
    ),
    "strata:baseline": BuildRecipe(
        component_id="strata:baseline",
        repo_url="https://github.com/niko1221/strata.git",
        build_kind="auto_native",
        binary_names=("strata",),
        notes="Strata local build",
    ),
    "strata:basalt": BuildRecipe(
        component_id="strata:basalt",
        repo_url="https://github.com/jesdga95/basalt.git",
        build_kind="auto_native",
        binary_names=("basalt",),
        notes="Basalt local build",
    ),
    "strata:basalt-ampere": BuildRecipe(
        component_id="strata:basalt-ampere",
        repo_url="https://github.com/dunkman/Basalt-Ampere.git",
        build_kind="auto_native",
        binary_names=("basalt",),
        cuda_arch_override="86",
        notes="Basalt-Ampere local build (sm_86)",
    ),
    "exllamav3:tabbyapi": BuildRecipe(
        component_id="exllamav3:tabbyapi",
        repo_url="https://github.com/theroyallab/tabbyAPI.git",
        build_kind="uv_python",
        binary_names=("start.sh", "main.py"),
        notes="TabbyAPI cloned + confined uv virtualenv",
    ),
}


@dataclass
class ProvisionTaskResult:
    task_id: str
    label: str
    status: Literal["done", "skipped", "warn", "failed"]
    detail: str
    binary_path: str | None = None


@dataclass
class ProvisionReport:
    tasks: list[ProvisionTaskResult] = field(default_factory=list)
    installed_binaries: dict[str, str] = field(default_factory=dict)

    @property
    def has_failures(self) -> bool:
        return any(t.status == "failed" for t in self.tasks)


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


def _find_built_binary(search_roots: list[Path], binary_names: tuple[str, ...]) -> Path | None:
    """Locate a built executable inside common build output directories."""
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


async def ensure_uv_installed(
    *,
    on_log: Callable[[str], None] | None = None,
) -> ProvisionTaskResult:
    """Ensure `uv` is available on PATH (installs via official Astral installer on Linux/macOS if missing)."""
    existing = shutil.which("uv")
    if not existing:
        local_uv = Path.home() / ".local" / "bin" / "uv"
        if local_uv.is_file():
            existing = str(local_uv)
    if existing:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="skipped",
            detail=f"already installed ({existing})",
            binary_path=existing,
        )

    if os.name != "posix":
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="warn",
            detail="uv not found on PATH — install from https://docs.astral.sh/uv/",
        )

    curl = shutil.which("curl")
    if not curl:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="failed",
            detail="curl is required to install uv automatically",
        )

    if on_log:
        on_log("$ curl -LsSf https://astral.sh/uv/install.sh | sh")
    rc, tail = await _run_logged_cmd(
        ["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
        on_log=on_log,
    )
    if rc != 0:
        return ProvisionTaskResult(
            task_id="uv",
            label="uv toolchain",
            status="failed",
            detail=f"uv installer exited with code {rc}: {tail.splitlines()[-1] if tail else ''}",
        )

    installed = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    return ProvisionTaskResult(
        task_id="uv",
        label="uv toolchain",
        status="done",
        detail=f"installed ({installed})",
        binary_path=installed if Path(installed).is_file() else None,
    )


async def clone_and_build_component(
    component_id: str,
    ws: Workspace,
    store: ConfigStore,
    hw: HardwareProfile | None = None,
    *,
    existing_binary: str | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> ProvisionTaskResult:
    """Clone a component repository into `CHASSIS_HOME/data/src/` and build it locally."""
    if existing_binary and Path(existing_binary).expanduser().is_file():
        resolved = str(Path(existing_binary).expanduser().resolve())
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="skipped",
            detail=f"using existing binary ({resolved})",
            binary_path=resolved,
        )

    recipe = COMPONENT_BUILD_RECIPES.get(component_id)
    if recipe is None:
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="warn",
            detail="no automatic build recipe; configure binary path later in Engines tab",
        )

    git_bin = shutil.which("git")
    if not git_bin:
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="failed",
            detail="git is not installed on PATH",
        )

    src_root = ws.data_dir / "src"
    src_root.mkdir(parents=True, exist_ok=True)
    repo_dir = src_root / sanitize_pkg_segment(component_id)

    # 1. Clone or fast-forward update
    if (repo_dir / ".git").is_dir():
        if on_stage:
            on_stage(f"Updating {component_id} repository...")
        if on_log:
            on_log(f"$ git -C {repo_dir} pull --ff-only")
        rc, tail = await _run_logged_cmd([git_bin, "-C", str(repo_dir), "pull", "--ff-only"], on_log=on_log)
        if rc != 0 and on_log:
            on_log(f"Warning: git pull returned {rc}; continuing with local checkout.")
    else:
        if on_stage:
            on_stage(f"Cloning {component_id} ({recipe.repo_url})...")
        if on_log:
            on_log(f"$ git clone --depth 1 {recipe.repo_url} {repo_dir}")
        rc, tail = await _run_logged_cmd(
            [git_bin, "clone", "--depth", "1", recipe.repo_url, str(repo_dir)],
            on_log=on_log,
        )
        if rc != 0:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"git clone failed (exit {rc})",
            )

    # 2. Build locally by recipe kind
    built_bin: Path | None = None
    out_dir = ws.bin_dir / "local" / sanitize_pkg_segment(component_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = str(max(1, (hw.cpu.recommended_threads if (hw and hw.cpu) else (os.cpu_count() or 4))))

    if recipe.build_kind == "go":
        go_bin = shutil.which("go")
        if not go_bin:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail="Go toolchain (`go`) not found on PATH — install Go or provide a llama-swap binary",
            )
        target_bin = out_dir / recipe.binary_names[0]
        if on_stage:
            on_stage(f"Building {component_id} with Go...")
        if on_log:
            on_log(f"$ go build -o {target_bin} .")
        rc, _tail = await _run_logged_cmd([go_bin, "build", "-o", str(target_bin), "."], cwd=repo_dir, on_log=on_log)
        if rc != 0:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"go build failed (exit {rc})",
            )
        built_bin = target_bin

    elif recipe.build_kind == "uv_python":
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if not Path(uv_bin).is_file():
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail="uv is required to provision confined Python engine virtualenv",
            )
        venv_dir = ws.venvs_dir / sanitize_pkg_segment(component_id)
        if on_stage:
            on_stage(f"Creating confined uv venv for {component_id}...")
        env = {**os.environ, **ws.uv_env()}
        rc, _ = await _run_logged_cmd([uv_bin, "venv", str(venv_dir)], cwd=repo_dir, env=env, on_log=on_log)
        if rc != 0:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"uv venv failed (exit {rc})",
            )
        venv_python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        req_file = repo_dir / "requirements.txt"
        if req_file.is_file():
            if on_stage:
                on_stage(f"Installing Python dependencies for {component_id}...")
            rc, _ = await _run_logged_cmd(
                [uv_bin, "pip", "install", "--python", str(venv_python), "-r", str(req_file)],
                cwd=repo_dir,
                env=env,
                on_log=on_log,
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"uv pip install failed (exit {rc})",
                )
        built_bin = _find_built_binary([repo_dir], recipe.binary_names) or venv_python

    else:
        # CMake + CUDA or auto-detected native build (CMakeLists.txt / Cargo.toml / Makefile)
        has_cmake = (repo_dir / "CMakeLists.txt").is_file()
        has_cargo = (repo_dir / "Cargo.toml").is_file()
        has_make = (repo_dir / "Makefile").is_file()

        if recipe.build_kind == "cmake_cuda" or has_cmake:
            cmake_bin = shutil.which("cmake")
            if not cmake_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="cmake not found on PATH — install cmake + CUDA toolkit to build locally",
                )
            build_dir = repo_dir / "build"
            has_gpu = bool(hw and hw.gpus)
            cfg_cmd = [cmake_bin, "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
            if has_gpu:
                cfg_cmd.append("-DGGML_CUDA=ON")
                arches = _derive_cuda_architectures(hw, recipe.cuda_arch_override)
                cfg_cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={arches}")
            cfg_cmd.extend(recipe.cmake_extra_args)

            if on_stage:
                on_stage(f"Configuring {component_id} with CMake...")
            if on_log:
                on_log("$ " + " ".join(cfg_cmd))
            rc, _ = await _run_logged_cmd(cfg_cmd, cwd=repo_dir, on_log=on_log)
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"cmake configure failed (exit {rc})",
                )

            build_cmd = [cmake_bin, "--build", str(build_dir), "--config", "Release", "-j", jobs]
            if recipe.cmake_target:
                build_cmd.extend(["--target", recipe.cmake_target])
            if on_stage:
                on_stage(f"Building {component_id} ({jobs} threads)...")
            if on_log:
                on_log("$ " + " ".join(build_cmd))
            rc, _ = await _run_logged_cmd(build_cmd, cwd=repo_dir, on_log=on_log)
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"cmake build failed (exit {rc})",
                )
            built_bin = _find_built_binary([build_dir / "bin", build_dir], recipe.binary_names)

        elif has_cargo:
            cargo_bin = shutil.which("cargo")
            if not cargo_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="cargo not found on PATH",
                )
            if on_stage:
                on_stage(f"Building {component_id} with Cargo...")
            rc, _ = await _run_logged_cmd([cargo_bin, "build", "--release"], cwd=repo_dir, on_log=on_log)
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"cargo build failed (exit {rc})",
                )
            built_bin = _find_built_binary([repo_dir / "target" / "release"], recipe.binary_names)

        elif has_make:
            make_bin = shutil.which("make")
            if not make_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="make not found on PATH",
                )
            if on_stage:
                on_stage(f"Building {component_id} with Make...")
            rc, _ = await _run_logged_cmd([make_bin, f"-j{jobs}"], cwd=repo_dir, on_log=on_log)
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"make failed (exit {rc})",
                )
            built_bin = _find_built_binary([repo_dir], recipe.binary_names)
        else:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="warn",
                detail=f"cloned to {repo_dir}, but no CMakeLists.txt/Cargo.toml/Makefile detected",
            )

    if built_bin is None or not built_bin.is_file():
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="warn",
            detail=f"build finished in {repo_dir}, but expected binary {recipe.binary_names} was not located",
        )

    # Register built binary into upstream.lock.json
    lock = store.load_upstream_lock()
    comp_lock = lock.components.get(component_id) or ComponentLock()
    comp_lock.local_binary = str(built_bin.resolve())
    lock.components[component_id] = comp_lock
    store.save_upstream_lock(lock)

    return ProvisionTaskResult(
        task_id=f"build:{component_id}",
        label=component_id,
        status="done",
        detail=f"built -> {built_bin.resolve()}",
        binary_path=str(built_bin.resolve()),
    )


def describe_component_install_action(
    component_id: str,
    detected_binaries: dict[str, str],
) -> str:
    """Return a concise UI badge describing how a component will be provisioned."""
    if component_id in detected_binaries:
        return "FOUND ON PATH"
    recipe = COMPONENT_BUILD_RECIPES.get(component_id)
    if recipe is None:
        return "manual binary"
    if recipe.build_kind == "go":
        return "git clone + go build"
    if recipe.build_kind == "uv_python":
        return "git clone + uv venv"
    if recipe.build_kind == "cmake_cuda":
        return "git clone + cmake/CUDA"
    return "git clone + local build"
