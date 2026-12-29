"""Confined CHASSIS_HOME workspace layout and uv environment helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from chassis.core.models import UpstreamLock


def default_chassis_home() -> Path:
    """Return the canonical default CHASSIS_HOME location."""
    return (Path.home() / ".local" / "share" / "chassis").resolve()


def find_chassis_home_pointer(start: Path | None = None) -> tuple[Path, Path] | None:
    """Walk up from *start* (default: cwd) looking for a ``.chassis-home`` pointer file."""
    current = Path(start).expanduser() if start is not None else Path.cwd()
    for _ in range(8):
        pointer = current / ".chassis-home"
        if pointer.is_file():
            try:
                lines = pointer.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                target = Path(stripped).expanduser()
                if not target.is_absolute():
                    target = pointer.parent / target
                return target.resolve(), pointer
            # Empty / comment-only pointer: keep walking up.
        if current.parent == current:
            break
        current = current.parent
    return None


def resolve_chassis_home_with_source(
    root: str | Path | None = None,
) -> tuple[Path, str]:
    """Resolve CHASSIS_HOME, returning ``(path, source)`` for diagnostics."""
    if root is not None:
        return Path(root).expanduser().resolve(), "flag"
    if env_home := os.environ.get("CHASSIS_HOME"):
        return Path(env_home).expanduser().resolve(), "env"
    if found := find_chassis_home_pointer():
        target, pointer_path = found
        return target, f"pointer:{pointer_path}"
    legacy = Path.home() / ".chassis"
    if legacy.exists():
        return legacy.resolve(), "legacy_default"
    return default_chassis_home(), "default"


def detect_git_repo_root(path: Path) -> Path | None:
    """Return the git repo root containing *path* (via a ``.git`` entry), or ``None``."""
    current = Path(path).expanduser()
    while True:
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent


def check_git_confinement_warnings(workspace_root: Path) -> list[str]:
    """Warn if *workspace_root* is inside a git repo without ``config/``/``data/`` ignored."""
    repo_root = detect_git_repo_root(workspace_root)
    if repo_root is None:
        return []
    warnings: list[str] = []
    if shutil.which("git"):
        git_usable = True
        for sub in ("config", "data"):
            try:
                result = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(workspace_root),
                        "check-ignore",
                        "-q",
                        "--",
                        str(workspace_root / sub),
                    ],
                    capture_output=True,
                    check=False,
                )
            except OSError:
                git_usable = False
                break
            if result.returncode not in (0, 1):
                git_usable = False
                break
            if result.returncode == 1:
                warnings.append(
                    f"CHASSIS_HOME {workspace_root} is inside git repo {repo_root} "
                    f"but {sub}/ is not gitignored"
                )
        if git_usable:
            return warnings
        warnings.clear()
    gitignore = repo_root / ".gitignore"
    try:
        content = gitignore.read_text(encoding="utf-8", errors="replace")
    except OSError:
        content = ""
    lines = {line.strip().lstrip("/") for line in content.splitlines()}
    for sub in ("config", "data"):
        if f"{sub}/" not in content and sub not in lines and f"{sub}/" not in lines:
            warnings.append(
                f"CHASSIS_HOME {workspace_root} is inside git repo {repo_root} "
                f"but {sub}/ is not gitignored"
            )
    return warnings


class WorkspaceError(RuntimeError):
    """Raised when workspace path resolution or confinement invariants fail."""


class Workspace:
    """Manages the self-contained CHASSIS_HOME directory layout."""

    def __init__(self, root: str | Path | None = None) -> None:
        resolved, source = resolve_chassis_home_with_source(root)
        self.root: Path = resolved
        self.resolution_source: str = source

    # ------------------------------------------------------------------
    # Config paths
    # ------------------------------------------------------------------
    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def hardware_json(self) -> Path:
        return self.config_dir / "hardware.json"

    @property
    def settings_json(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def configs_dir(self) -> Path:
        return self.config_dir / "configs.d"

    @property
    def engines_dir(self) -> Path:
        return self.config_dir / "engines.d"

    @property
    def roles_yaml(self) -> Path:
        return self.config_dir / "roles.yaml"

    @property
    def model_families_json(self) -> Path:
        return self.config_dir / "model_families.json"

    @property
    def upstream_lock_json(self) -> Path:
        return self.config_dir / "upstream.lock.json"

    @property
    def recovery_journal_json(self) -> Path:
        return self.config_dir / "recovery_journal.json"

    @property
    def llama_swap_yaml(self) -> Path:
        return self.config_dir / "llama-swap.yaml"

    @property
    def llama_swap_pending_yaml(self) -> Path:
        return self.config_dir / "llama-swap.pending.yaml"

    @property
    def auth_yaml(self) -> Path:
        return self.config_dir / "auth.yaml"

    @property
    def secrets_env(self) -> Path:
        return self.config_dir / "secrets.env"

    @property
    def bench_profiles_dir(self) -> Path:
        return self.config_dir / "bench_profiles"

    @property
    def plugins_dir(self) -> Path:
        return self.config_dir / "plugins"

    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def bin_pkg_dir(self) -> Path:
        return self.data_dir / "bin" / "pkg"

    @property
    def python_dir(self) -> Path:
        return self.data_dir / "python"

    @property
    def venvs_dir(self) -> Path:
        return self.data_dir / "venvs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def templates_dir(self) -> Path:
        return self.data_dir / "templates"

    @property
    def loras_dir(self) -> Path:
        return self.data_dir / "loras"

    @property
    def db_dir(self) -> Path:
        return self.data_dir / "db"

    @property
    def db_path(self) -> Path:
        return self.db_dir / "chassis.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def uv_cache_dir(self) -> Path:
        return self.cache_dir / "uv"

    @property
    def hf_cache_dir(self) -> Path:
        return self.cache_dir / "hf"

    @property
    def npm_cache_dir(self) -> Path:
        return self.cache_dir / "npm"

    @property
    def xdg_cache_dir(self) -> Path:
        return self.cache_dir / "xdg"

    @property
    def prompt_cache_dir(self) -> Path:
        return self.cache_dir / "prompts"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "r"

    @property
    def run_dir(self) -> Path:
        return self.data_dir / "run"

    def all_directories(self) -> list[Path]:
        return [
            self.root,
            self.config_dir,
            self.configs_dir,
            self.engines_dir,
            self.bench_profiles_dir,
            self.plugins_dir,
            self.data_dir,
            self.bin_pkg_dir,
            self.python_dir,
            self.venvs_dir,
            self.models_dir,
            self.templates_dir,
            self.loras_dir,
            self.db_dir,
            self.cache_dir,
            self.uv_cache_dir,
            self.hf_cache_dir,
            self.npm_cache_dir,
            self.xdg_cache_dir,
            self.prompt_cache_dir,
            self.logs_dir,
            self.runtime_dir,
            self.run_dir,
        ]

    def ensure_layout(self) -> None:
        """Create all required CHASSIS_HOME directories idempotently."""
        for directory in self.all_directories():
            directory.mkdir(parents=True, exist_ok=True)

    def confined_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return an environment dict confining all cache/toolchain dirs inside CHASSIS_HOME."""
        env = dict(os.environ if base_env is None else base_env)
        env["CHASSIS_HOME"] = str(self.root)
        env["UV_PYTHON_INSTALL_DIR"] = str(self.python_dir)
        env["UV_CACHE_DIR"] = str(self.uv_cache_dir)
        env["HF_HOME"] = str(self.hf_cache_dir)
        env["HF_HUB_CACHE"] = str(self.hf_cache_dir / "hub")
        env["NPM_CONFIG_CACHE"] = str(self.npm_cache_dir)
        env["npm_config_cache"] = str(self.npm_cache_dir)
        env["XDG_CACHE_HOME"] = str(self.xdg_cache_dir)
        return env

    def uv_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return an environment dict that confines uv Python installs and caches inside CHASSIS_HOME."""
        return self.confined_env(base_env)

    def resolve_component_binary(
        self,
        lock: UpstreamLock,
        component: str,
        version: str | None = None,
    ) -> Path:
        """Resolve an installed binary directly from upstream.lock.json without OS symlinks.

        Supports explicit `local_binary` overrides (e.g., custom local builds) when no specific
        version override is requested; lockfile-managed versions remain strictly confined inside
        `data/bin/pkg/`.
        """
        comp = lock.components.get(component)
        if comp is None:
            raise WorkspaceError(f"Component '{component}' not found in upstream.lock.json")

        if version is None and comp.local_binary:
            local_path = Path(comp.local_binary).expanduser().resolve()
            if not local_path.is_file():
                raise WorkspaceError(
                    f"Configured local_binary for '{component}' does not exist: {local_path}"
                )
            return local_path

        target_version = version or comp.active_version
        if not target_version:
            raise WorkspaceError(f"Component '{component}' has no active version")
        ver_info = comp.versions.get(target_version)
        if ver_info is None:
            raise WorkspaceError(
                f"Version '{target_version}' not found for component '{component}'"
            )

        # Lexical containment check (reject `..` traversal) without dereferencing
        # the final `bin/python` symlink inside `data/venvs/` so `pyvenv.cfg` stays active.
        raw_parts = (*Path(ver_info.install_dir).parts, *Path(ver_info.binary_relpath).parts)
        if (
            any(part == ".." for part in raw_parts)
            or Path(ver_info.install_dir).is_absolute()
            or Path(ver_info.binary_relpath).is_absolute()
        ):
            raise WorkspaceError(
                f"Resolved path escapes confined bin/pkg or venvs directory (traversal/absolute segment in '{component}')"
            )

        lexical_candidate = Path(
            os.path.normpath(str(self.root / ver_info.install_dir / ver_info.binary_relpath))
        )
        pkg_root = self.bin_pkg_dir.resolve()
        venvs_root = self.venvs_dir.resolve()
        py_root = self.python_dir.resolve()

        in_pkg = lexical_candidate.is_relative_to(pkg_root)
        in_venvs = lexical_candidate.is_relative_to(venvs_root)

        if not (in_pkg or in_venvs):
            raise WorkspaceError(
                f"Resolved binary path {lexical_candidate} escapes confined bin/pkg or venvs directory"
            )

        if in_pkg:
            resolved_pkg = lexical_candidate.resolve()
            if not resolved_pkg.is_relative_to(pkg_root):
                raise WorkspaceError(
                    f"Resolved binary path {resolved_pkg} escapes confined bin/pkg directory {pkg_root}"
                )
            return resolved_pkg

        # For data/venvs/ entries: ensure no intermediate directory symlink escapes venvs/,
        # while still permitting the final `bin/python` symlink to point into confined data/python/
        # or allowed system Python prefixes.
        if not lexical_candidate.parent.resolve().is_relative_to(venvs_root):
            raise WorkspaceError(
                f"Venv directory path {lexical_candidate.parent} resolves outside confined venvs directory {venvs_root}"
            )
        if lexical_candidate.is_symlink():
            target = lexical_candidate.resolve()
            allowed_targets = [
                venvs_root,
                py_root,
                Path(sys.base_prefix).resolve(),
                Path("/usr"),
                Path("/opt"),
                Path("/bin"),
                Path("/lib"),
            ]
            if not any(target.is_relative_to(root) for root in allowed_targets):
                raise WorkspaceError(f"Venv symlink target {target} escapes allowed Python roots")
        return lexical_candidate
