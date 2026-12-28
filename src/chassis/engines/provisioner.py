"""Unified EngineProvisioner for binaries, git builds, versioned uv venvs, and atomic lockfile staging."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import platform as _platform
import re
import shutil
import stat
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from chassis.core.config_store import ConfigStore
from chassis.core.hashing import sha256_file
from chassis.core.models import (
    ComponentLock,
    ComponentVersion,
    HardwareProfile,
)
from chassis.core.paths import safe_resolve_under
from chassis.core.workspace import Workspace
from chassis.engines.manifest import ComponentManifest, ProvisioningStrategy
from chassis.engines.registry import EngineRegistry, build_registry
from chassis.updates.fetcher import (
    fetch_github_release,
    sanitize_pkg_segment,
    stage_candidate_binary,
)


@dataclass
class ProvisionTaskResult:
    task_id: str
    label: str
    status: Literal["done", "skipped", "warn", "failed"]
    detail: str
    binary_path: str | None = None
    version: str | None = None
    missing_egress_hosts: list[str] = field(default_factory=list)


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


_SHA256_HEX_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def _platform_key_candidates(hw: HardwareProfile | None) -> list[str]:
    os_key = "windows" if os.name == "nt" else "linux"
    machine = _platform.machine().lower()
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
    async with httpx.AsyncClient(proxy=proxy_url, follow_redirects=True, timeout=20.0) as client:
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


class EngineProvisioner:
    """Manifest-driven provisioner for native binaries, source builds, and versioned uv venvs."""

    def __init__(
        self,
        workspace: Workspace,
        config_store: ConfigStore,
        registry: EngineRegistry | None = None,
        *,
        proxy_url: str | None = None,
    ) -> None:
        self.workspace = workspace
        self.config_store = config_store
        self.registry = registry or build_registry(workspace)
        self.proxy_url = proxy_url

    def get_component_manifest(self, component_id: str) -> ComponentManifest | None:
        try:
            return self.registry.get_component(component_id)
        except KeyError:
            return None

    def required_egress_hosts(self, component_id: str) -> list[str]:
        manifest = self.get_component_manifest(component_id)
        if manifest is None:
            return []
        hosts: list[str] = []
        for strat in manifest.provisioning.strategies:
            hosts.extend(strat.egress_hosts)
        return list(dict.fromkeys(hosts))

    def build_uv_venv_plan(
        self,
        component_id: str,
        *,
        version: str = "latest",
        python_version: str | None = None,
    ) -> dict[str, Any]:
        """Return the confined versioned `uv` venv provisioning plan inside CHASSIS_HOME/data/venvs/."""
        manifest = self.get_component_manifest(component_id)
        uv_strat = (
            next((s for s in manifest.provisioning.strategies if s.method == "uv_venv"), None)
            if manifest is not None
            else None
        )
        py_ver = python_version or (uv_strat.python_version if uv_strat else "3.12")
        comp_seg = sanitize_pkg_segment(component_id)
        ver_seg = sanitize_pkg_segment(version)
        venv_dir = self.workspace.venvs_dir / comp_seg / ver_seg
        env = _apply_proxy_env(self.workspace.uv_env(), self.proxy_url)
        return {
            "component": component_id,
            "version": ver_seg,
            "venv_dir": str(venv_dir),
            "install_dir": f"data/venvs/{comp_seg}/{ver_seg}",
            "binary_relpath": "Scripts/python.exe" if os.name == "nt" else "bin/python",
            "create_argv": ["uv", "venv", "--python", py_ver, str(venv_dir)],
            "packages": list(uv_strat.packages) if uv_strat else [],
            "egress_hosts": list(uv_strat.egress_hosts) if uv_strat else [],
            "env": env,
        }

    def describe_install_action(
        self,
        component_id: str,
        detected_binaries: dict[str, str],
    ) -> str:
        if component_id in detected_binaries:
            return "FOUND ON PATH"
        manifest = self.get_component_manifest(component_id)
        if manifest is None or not manifest.provisioning.strategies:
            return "manual binary"
        methods = [s.method for s in manifest.provisioning.strategies]
        if "uv_venv" in methods:
            return "confined uv venv"
        if "git_go" in methods:
            return "release / go build"
        if "git_cmake" in methods:
            return "release / cmake+CUDA"
        if "git_script" in methods:
            return "release / script build" if "github_release" in methods else "script build"
        if "github_release" in methods:
            return "release / local build"
        return "local build"

    def _register_versioned_component(
        self,
        *,
        component_id: str,
        manifest: ComponentManifest,
        version: str,
        install_rel: str,
        binary_relpath: str,
        asset_name: str,
        source_url: str,
        sha256: str,
    ) -> None:
        lock = self.config_store.load_upstream_lock()
        comp_lock = lock.components.get(component_id) or ComponentLock(
            repo=manifest.provisioning.repo,
            family=getattr(manifest, "family", None),
        )
        if comp_lock.active_version and comp_lock.active_version != version:
            comp_lock.previous_version = comp_lock.active_version
        comp_lock.versions[version] = ComponentVersion(
            platform="windows-amd64" if os.name == "nt" else "linux-amd64",
            asset=asset_name,
            url=source_url,
            sha256=sha256,
            install_dir=install_rel,
            binary_relpath=binary_relpath,
        )
        comp_lock.active_version = version
        comp_lock.local_binary = None
        lock.components[component_id] = comp_lock
        self.config_store.save_upstream_lock(lock)

    async def provision_component(
        self,
        component_id: str,
        hw: HardwareProfile | None = None,
        *,
        existing_binary: str | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> ProvisionTaskResult:
        """Provision a component declaratively via its manifest strategies into confined versioned dirs."""
        self.workspace.ensure_layout()
        if existing_binary and Path(existing_binary).expanduser().is_file():
            resolved = str(Path(existing_binary).expanduser().resolve())
            lock = self.config_store.load_upstream_lock()
            comp_lock = lock.components.get(component_id) or ComponentLock()
            comp_lock.local_binary = resolved
            lock.components[component_id] = comp_lock
            self.config_store.save_upstream_lock(lock)
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="skipped",
                detail=f"using existing binary ({resolved})",
                binary_path=resolved,
            )

        manifest = self.get_component_manifest(component_id)
        if manifest is None or not manifest.provisioning.strategies:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="warn",
                detail="no provisioning strategy in manifest; configure binary path manually",
            )

        # Prefer uv_venv for Python runtimes, then github_release, else source builds (git_go, git_cmake, git_auto_native, git_script)
        uv_strat = next((s for s in manifest.provisioning.strategies if s.method == "uv_venv"), None)
        if uv_strat is not None:
            return await self._provision_uv_venv(
                component_id, manifest, uv_strat, on_stage=on_stage, on_log=on_log
            )

        gh_strat = next((s for s in manifest.provisioning.strategies if s.method == "github_release"), None)
        build_strat = next(
            (s for s in manifest.provisioning.strategies if s.method in {"git_go", "git_cmake", "git_auto_native", "git_script"}),
            None,
        )
        if gh_strat is not None:
            gh_res = await self._provision_github_release(
                component_id, manifest, gh_strat, hw, on_stage=on_stage, on_log=on_log
            )
            if gh_res.status == "done" or build_strat is None:
                return gh_res
            if on_log:
                on_log(f"github_release strategy did not complete ({gh_res.detail}); falling back to {build_strat.method}.")

        if build_strat is not None:
            return await self._provision_git_build(
                component_id, manifest, build_strat, hw, on_stage=on_stage, on_log=on_log
            )

        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="warn",
            detail="no supported provisioning strategy matched manifest",
        )

    async def _provision_github_release(
        self,
        component_id: str,
        manifest: ComponentManifest,
        strat: ProvisioningStrategy,
        hw: HardwareProfile | None,
        *,
        on_stage: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> ProvisionTaskResult:
        repo = manifest.provisioning.repo
        if not repo:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"No provisioning.repo declared for {component_id}",
            )

        if on_stage:
            on_stage(f"Fetching latest GitHub release for {component_id} ({repo})...")
        try:
            release = await fetch_github_release(
                component_id,
                repo=repo,
                proxy_url=self.proxy_url,
                registry=self.registry,
            )
        except Exception as exc:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"GitHub release fetch failed for {repo}: {exc}",
            )

        asset = _match_release_asset(release.assets, strat.asset_patterns, hw)
        if asset is None or not asset.get("url"):
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="warn",
                detail=f"No release asset matched current platform patterns for {component_id}@{release.version}",
            )

        os_key = "windows" if os.name == "nt" else "linux"
        platform_label = "windows-amd64" if os.name == "nt" else "linux-amd64"
        binary_relpath = (
            manifest.provisioning.binary_relpath.get(os_key)
            or (manifest.provisioning.binary_names[0] if manifest.provisioning.binary_names else sanitize_pkg_segment(component_id))
        )

        expected_sha256: str | None = None
        try:
            expected_sha256 = await _resolve_release_asset_sha256(
                asset,
                release.assets,
                proxy_url=self.proxy_url,
            )
        except Exception as exc:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"Failed to fetch SHA-256 checksum for {asset.get('name')}: {exc}",
            )

        if expected_sha256 and on_log:
            on_log(f"Verifying SHA-256 for {asset.get('name')}: {expected_sha256[:12]}...")

        if on_stage:
            on_stage(f"Downloading & staging {component_id}@{release.version} ({asset.get('name')})...")
        try:
            staged = await stage_candidate_binary(
                workspace=self.workspace,
                component=component_id,
                version=release.version,
                source=str(asset["url"]),
                binary_relpath=binary_relpath,
                expected_sha256=expected_sha256,
                platform_label=platform_label,
                proxy_url=self.proxy_url,
            )
        except Exception as exc:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"Staging {component_id}@{release.version} failed: {exc}",
            )

        self._register_versioned_component(
            component_id=component_id,
            manifest=manifest,
            version=release.version,
            install_rel=staged.install_dir,
            binary_relpath=staged.binary_relpath,
            asset_name=staged.asset,
            source_url=staged.url,
            sha256=staged.sha256,
        )
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="done",
            detail=f"staged release ({release.version}) -> {staged.binary_path}",
            binary_path=str(staged.binary_path),
            version=release.version,
        )

    async def _provision_uv_venv(
        self,
        component_id: str,
        manifest: ComponentManifest,
        strat: ProvisioningStrategy,
        *,
        on_stage: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> ProvisionTaskResult:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if not Path(uv_bin).is_file():
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail="uv is required to provision confined Python engine virtualenv",
            )

        comp_seg = sanitize_pkg_segment(component_id)
        env = _apply_proxy_env(self.workspace.uv_env(), self.proxy_url)
        ver_seg: str | None = None
        git_url = f"https://github.com/{manifest.provisioning.repo}.git" if manifest.provisioning.repo else None

        # If git_source_subdir is set (e.g. TabbyAPI), clone into a temp checkout to determine SHA,
        # then pin the source directly inside data/venvs/<comp_seg>/<ver>/<git_source_subdir>/ for atomic rollback.
        cloned_tmp: Path | None = None
        if strat.git_source_subdir and git_url:
            git_bin = shutil.which("git")
            if not git_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="git is not installed on PATH",
                )
            cloned_tmp = self.workspace.cache_dir / f"git_venv_{comp_seg}"
            if cloned_tmp.exists():
                shutil.rmtree(cloned_tmp)
            if on_stage:
                on_stage(f"Cloning {component_id} ({git_url})...")
            rc, _ = await _run_logged_cmd(
                [git_bin, "clone", "--depth", "1", git_url, str(cloned_tmp)],
                env=env,
                on_log=on_log,
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"git clone failed (exit {rc})",
                )
            ver_seg = await _git_short_sha(git_bin, cloned_tmp)

        venvs_base = self.workspace.root / "data" / "venvs" / comp_seg
        venvs_base.mkdir(parents=True, exist_ok=True)
        binary_rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"

        # Stage into an isolated sibling directory first so an existing active venv is never
        # clobbered mid-install and PyPI-only engines (e.g. vLLM) retain rollback versions.
        staging_dir = venvs_base / f".staging-{uuid.uuid4().hex[:8]}"
        try:
            if on_stage:
                stage_label = ver_seg or "staging"
                on_stage(f"Creating confined uv venv for {component_id} ({stage_label})...")
            rc, _ = await _run_logged_cmd(
                [uv_bin, "venv", "--python", strat.python_version, str(staging_dir)],
                env=env,
                on_log=on_log,
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"uv venv failed (exit {rc})",
                )

            staging_python = staging_dir / binary_rel

            if cloned_tmp is not None and strat.git_source_subdir:
                pinned_src = safe_resolve_under(staging_dir, strat.git_source_subdir, allow_self=False)
                shutil.move(str(cloned_tmp), str(pinned_src))
                cloned_tmp = None
                if strat.requirements_file:
                    req_file = safe_resolve_under(pinned_src, strat.requirements_file, allow_self=False)
                    if req_file.is_file():
                        if on_stage:
                            on_stage(f"Installing requirements for {component_id}...")
                        rc, _ = await _run_logged_cmd(
                            [uv_bin, "pip", "install", "--python", str(staging_python), "-r", str(req_file)],
                            cwd=pinned_src,
                            env=env,
                            on_log=on_log,
                        )
                        if rc != 0:
                            return ProvisionTaskResult(
                                task_id=f"build:{component_id}",
                                label=component_id,
                                status="failed",
                                detail=f"uv pip install -r {strat.requirements_file} failed (exit {rc})",
                            )

            if strat.packages:
                if on_stage:
                    on_stage(f"Installing Python packages for {component_id}...")
                rc, _ = await _run_logged_cmd(
                    [uv_bin, "pip", "install", "--python", str(staging_python), *strat.packages],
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

            if ver_seg is None:
                ver_seg = await _probe_installed_pkg_version(staging_python, strat.packages, env=env)

            # Avoid overwriting the currently active version in-place so rollback stays intact
            existing_lock = self.config_store.load_upstream_lock().components.get(component_id)
            if existing_lock and existing_lock.active_version == ver_seg and (venvs_base / ver_seg).exists():
                suffix = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
                ver_seg = sanitize_pkg_segment(f"{ver_seg}-{suffix}")

            install_rel = f"data/venvs/{comp_seg}/{ver_seg}"
            venv_dir = self.workspace.root / install_rel
            if venv_dir.exists():
                shutil.rmtree(venv_dir)
            shutil.move(str(staging_dir), str(venv_dir))
        finally:
            if cloned_tmp is not None and cloned_tmp.exists():
                shutil.rmtree(cloned_tmp, ignore_errors=True)
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        venv_python = venv_dir / binary_rel

        sha = sha256_file(venv_python.resolve()) if venv_python.exists() else ""
        self._register_versioned_component(
            component_id=component_id,
            manifest=manifest,
            version=ver_seg,
            install_rel=install_rel,
            binary_relpath=binary_rel,
            asset_name=f"{comp_seg}-{ver_seg}-venv",
            source_url=git_url or f"pypi://{','.join(strat.packages)}",
            sha256=sha,
        )
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="done",
            detail=f"provisioned venv ({ver_seg}) -> {venv_python}",
            binary_path=str(venv_python),
            version=ver_seg,
        )

    async def _provision_git_build(
        self,
        component_id: str,
        manifest: ComponentManifest,
        strat: ProvisioningStrategy,
        hw: HardwareProfile | None,
        *,
        on_stage: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> ProvisionTaskResult:
        git_bin = shutil.which("git")
        if not git_bin:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail="git is not installed on PATH",
            )
        if not manifest.provisioning.repo:
            return ProvisionTaskResult(
                task_id=f"build:{component_id}",
                label=component_id,
                status="failed",
                detail=f"No provisioning.repo declared for {component_id}",
            )

        repo_url = f"https://github.com/{manifest.provisioning.repo}.git"
        comp_seg = sanitize_pkg_segment(component_id)
        src_root = self.workspace.data_dir / "src"
        src_root.mkdir(parents=True, exist_ok=True)
        repo_dir = src_root / comp_seg
        build_env = self.workspace.confined_env()
        go_dir = self.workspace.cache_dir / "go"
        go_build_dir = self.workspace.cache_dir / "go-build"
        cargo_dir = self.workspace.cache_dir / "cargo"
        for d in (go_dir, go_build_dir, cargo_dir):
            d.mkdir(parents=True, exist_ok=True)
        build_env["GOPATH"] = str(go_dir)
        build_env["GOCACHE"] = str(go_build_dir)
        build_env["CARGO_HOME"] = str(cargo_dir)
        env = _apply_proxy_env(build_env, self.proxy_url)

        if (repo_dir / ".git").is_dir():
            if on_stage:
                on_stage(f"Updating {component_id} repository...")
            rc, _ = await _run_logged_cmd(
                [git_bin, "-C", str(repo_dir), "pull", "--ff-only"], env=env, on_log=on_log
            )
            if rc != 0 and on_log:
                on_log(f"Warning: git pull returned {rc}; continuing with local checkout.")
        else:
            if on_stage:
                on_stage(f"Cloning {component_id} ({repo_url})...")
            rc, _ = await _run_logged_cmd(
                [git_bin, "clone", "--depth", "1", repo_url, str(repo_dir)], env=env, on_log=on_log
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"git clone failed (exit {rc})",
                )

        ver_seg = await _git_short_sha(git_bin, repo_dir)
        install_rel = f"data/bin/pkg/{comp_seg}/{ver_seg}"
        install_dir = (self.workspace.root / install_rel).resolve()
        if install_dir.exists():
            shutil.rmtree(install_dir)
        install_dir.mkdir(parents=True, exist_ok=True)

        jobs = str(max(1, (hw.cpu.recommended_threads if (hw and hw.cpu) else (os.cpu_count() or 4))))
        binary_names = manifest.provisioning.binary_names or [comp_seg]
        built_bin: Path | None = None
        stage_source_dir: Path | None = None
        nvcc_path, cuda_lib64 = _discover_cuda_toolchain(env)
        native_env = _apply_cuda_build_env(env, nvcc_path, cuda_lib64)

        if strat.method == "git_go":
            go_bin = shutil.which("go")
            if not go_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="Go toolchain (`go`) not found on PATH",
                )
            target_bin = install_dir / binary_names[0]
            if on_stage:
                on_stage(f"Building {component_id} with Go...")
            rc, _ = await _run_logged_cmd(
                [go_bin, "build", "-o", str(target_bin), "."], cwd=repo_dir, env=env, on_log=on_log
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"go build failed (exit {rc})",
                )
            built_bin = target_bin
        elif strat.method == "git_script":
            if not strat.script:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"git_script strategy for {component_id} is missing 'script'",
                )
            script_path = safe_resolve_under(repo_dir, strat.script, allow_self=False)
            if not script_path.is_file():
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"build script {strat.script!r} not found in {repo_dir}",
                )
            bash_bin = shutil.which("bash")
            if not bash_bin:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail="bash not found on PATH",
                )
            script_env = dict(native_env)
            script_env.setdefault("JOBS", jobs)
            if on_stage:
                on_stage(f"Running {strat.script} for {component_id}...")
            rc, tail = await _run_logged_cmd(
                [bash_bin, str(script_path), *strat.script_args],
                cwd=repo_dir,
                env=script_env,
                on_log=on_log,
            )
            if rc != 0:
                return ProvisionTaskResult(
                    task_id=f"build:{component_id}",
                    label=component_id,
                    status="failed",
                    detail=f"{strat.script} failed (exit {rc}): {tail.splitlines()[-1] if tail else ''}".strip(),
                )
            if strat.stage_dir:
                candidate_stage = safe_resolve_under(repo_dir, strat.stage_dir, allow_self=False)
                if candidate_stage.is_dir():
                    stage_source_dir = candidate_stage
            built_bin = _find_built_binary(
                [*([] if stage_source_dir is None else [stage_source_dir]), repo_dir / "build" / "bin", repo_dir],
                binary_names,
            )
        else:
            has_cmake = (repo_dir / "CMakeLists.txt").is_file()
            has_cargo = (repo_dir / "Cargo.toml").is_file()
            has_make = (repo_dir / "Makefile").is_file()

            if strat.method == "git_cmake" or has_cmake:
                cmake_bin = shutil.which("cmake")
                if not cmake_bin:
                    return ProvisionTaskResult(
                        task_id=f"build:{component_id}",
                        label=component_id,
                        status="failed",
                        detail="cmake not found on PATH",
                    )
                build_dir = repo_dir / "build"
                has_gpu = bool(hw and hw.gpus)
                cfg_cmd = [cmake_bin, "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
                if has_gpu:
                    arches = _derive_cuda_architectures(hw, strat.cuda_arch_override)
                    cfg_cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={arches}")
                    if nvcc_path and not any(a.startswith("-DCMAKE_CUDA_COMPILER=") for a in strat.cmake_args):
                        cfg_cmd.append(f"-DCMAKE_CUDA_COMPILER={nvcc_path}")
                cfg_cmd.extend(strat.cmake_args)
                if on_stage:
                    on_stage(f"Configuring {component_id} with CMake...")
                rc, _ = await _run_logged_cmd(cfg_cmd, cwd=repo_dir, env=native_env, on_log=on_log)
                if rc != 0:
                    return ProvisionTaskResult(
                        task_id=f"build:{component_id}",
                        label=component_id,
                        status="failed",
                        detail=f"cmake configure failed (exit {rc})",
                    )
                build_cmd = [cmake_bin, "--build", str(build_dir), "--config", "Release", "-j", jobs]
                if strat.cmake_target:
                    build_cmd.extend(["--target", strat.cmake_target])
                if on_stage:
                    on_stage(f"Building {component_id} ({jobs} threads)...")
                rc, _ = await _run_logged_cmd(build_cmd, cwd=repo_dir, env=native_env, on_log=on_log)
                if rc != 0:
                    return ProvisionTaskResult(
                        task_id=f"build:{component_id}",
                        label=component_id,
                        status="failed",
                        detail=f"cmake build failed (exit {rc})",
                    )
                if strat.stage_dir and (repo_dir / strat.stage_dir).is_dir():
                    stage_source_dir = repo_dir / strat.stage_dir
                built_bin = _find_built_binary(
                    [*([] if stage_source_dir is None else [stage_source_dir]), build_dir / "bin", build_dir],
                    binary_names,
                )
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
                rc, _ = await _run_logged_cmd([cargo_bin, "build", "--release"], cwd=repo_dir, env=env, on_log=on_log)
                if rc != 0:
                    return ProvisionTaskResult(
                        task_id=f"build:{component_id}",
                        label=component_id,
                        status="failed",
                        detail=f"cargo build failed (exit {rc})",
                    )
                built_bin = _find_built_binary([repo_dir / "target" / "release"], binary_names)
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
                rc, _ = await _run_logged_cmd([make_bin, f"-j{jobs}"], cwd=repo_dir, env=env, on_log=on_log)
                if rc != 0:
                    return ProvisionTaskResult(
                        task_id=f"build:{component_id}",
                        label=component_id,
                        status="failed",
                        detail=f"make failed (exit {rc})",
                    )
                built_bin = _find_built_binary([repo_dir], binary_names)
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
                detail=f"build finished in {repo_dir}, but expected binary {binary_names} was not located",
            )

        # Stage entire stage_dir (so colocated libllama.so / libggml*.so / .dll travel with binary) or binary itself
        if stage_source_dir is not None and stage_source_dir.is_dir():
            for entry in stage_source_dir.iterdir():
                dst = install_dir / entry.name
                if entry.is_dir():
                    shutil.copytree(entry, dst, symlinks=True, dirs_exist_ok=True)
                elif entry.is_file() or entry.is_symlink():
                    shutil.copy2(entry, dst, follow_symlinks=False)
            staged_bin = install_dir / built_bin.name
            if not staged_bin.is_file():
                shutil.copy2(built_bin, staged_bin)
        elif not built_bin.resolve().is_relative_to(install_dir):
            staged_bin = install_dir / built_bin.name
            shutil.copy2(built_bin, staged_bin)
        else:
            staged_bin = built_bin

        if os.name == "posix" and staged_bin.is_file():
            staged_bin.chmod(staged_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        if strat.method in {"git_script", "git_cmake", "git_auto_native"}:
            await _patch_staged_rpath(install_dir, staged_bin, cuda_lib64, env=env)

        binary_rel = str(staged_bin.resolve().relative_to(install_dir))
        sha = sha256_file(staged_bin)
        self._register_versioned_component(
            component_id=component_id,
            manifest=manifest,
            version=ver_seg,
            install_rel=install_rel,
            binary_relpath=binary_rel,
            asset_name=staged_bin.name,
            source_url=repo_url,
            sha256=sha,
        )
        return ProvisionTaskResult(
            task_id=f"build:{component_id}",
            label=component_id,
            status="done",
            detail=f"built & staged ({ver_seg}) -> {staged_bin}",
            binary_path=str(staged_bin),
            version=ver_seg,
        )
