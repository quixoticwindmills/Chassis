"""Worker supervisor shim (`chassis _worker`) orchestrating isolation, synthesis, and NVML barrier."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from chassis.core.config_store import ConfigStore, read_json
from chassis.core.models import HardwareProfile, HostMemoryInfo, ModelArtifact, RunConfig
from chassis.core.proc import ProcessIdentity, capture_process_identity, is_pid_alive
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter, LaunchSpec
from chassis.engines.registry import build_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry, inspect_gguf_artifact
from chassis.library.loras import LoraRegistry, validate_config_lora_binding
from chassis.library.templates import ChatTemplateRegistry
from chassis.worker.containment_linux import LinuxContainmentHandle, spawn_linux_contained
from chassis.worker.containment_windows import WindowsContainmentHandle, spawn_windows_contained
from chassis.worker.nvml_barrier import (
    NvmlBarrierResult,
    snapshot_host_pids,
    wait_for_nvml_vram_release,
)
from chassis.worker.sandbox_linux import TcpToUdsBridge, build_bwrap_argv

INNER_SANDBOX_PORT = 18080
DEFAULT_SANDBOX_SHM_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB /dev/shm for multi-GPU IPC/NCCL

_PROTECTED_ENV_KEYS = frozenset({
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "PATH",
    "HOME",
    "TMPDIR",
    "CHASSIS_HOME",
})

_FORBIDDEN_EXTRA_ENV_KEYS = {
    "LD_PRELOAD",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "BASH_ENV",
    "ENV",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "CHASSIS_ADMIN_TOKEN",
    "CHASSIS_DAEMON_TOKEN",
    "CHASSIS_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
}
_SECRET_ENV_KEY_RE = re.compile(
    r"(^|_)(API_KEY|SECRET|PASS|PASSWD|PASSWORD|PASS_HASH|AUTH_TOKEN|ACCESS_TOKEN|ADMIN_TOKEN|HF_TOKEN|PRIVATE_KEY|COOKIE)($|_)"
)

_WINDOWS_SYSTEM_ENV_ALLOWLIST = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PROGRAMFILES",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "SYSTEMDRIVE",
    "PROGRAMDATA",
    "CUDA_PATH",
)


class WorkerSpecFile(BaseModel):
    """Serialized launch payload for ephemeral benchmark/canary/lease workers."""

    config: RunConfig
    artifact: ModelArtifact
    binary_path: str
    template_path: str | None = None
    lora_paths: dict[int, str] = {}
    prefer_systemd: bool = True
    nonce: str | None = None


@dataclass
class WorkerRunResult:
    exit_code: int
    containment_mode: str
    sanitized_env: dict[str, str] = field(default_factory=dict)
    snapshotted_pids: set[int] = field(default_factory=set)
    nvml_result: NvmlBarrierResult | None = None
    run_dir_cleaned: bool = True


def _is_allowed_extra_env_key(key: str) -> bool:
    upper = key.upper().strip()
    if not upper or upper in _FORBIDDEN_EXTRA_ENV_KEYS:
        return False
    return _SECRET_ENV_KEY_RE.search(upper) is None


def resolve_config_launch_assets(
    config: RunConfig,
    artifact: ModelArtifact,
    *,
    config_store: ConfigStore,
    template_registry: ChatTemplateRegistry | None = None,
    lora_registry: LoraRegistry | None = None,
) -> tuple[Path | None, dict[int, Path], Path | None]:
    """Resolve `(template_path, lora_paths, mmproj_path)` for a config; fail loudly on missing LoRAs."""
    workspace = config_store.workspace

    mmproj_path: Path | None = None
    if config.runtime.mmproj_path:
        mmproj_path = Path(config.runtime.mmproj_path)
    elif artifact.mmproj_path:
        mmproj_path = Path(artifact.mmproj_path)
    elif config.runtime.enable_vision:
        families_cfg = config_store.load_model_families()
        for fam in families_cfg.families:
            if artifact.artifact_id in fam.artifact_ids:
                resolved_mmproj = fam.default_mmproj_path
                if not resolved_mmproj:
                    for comp in fam.companions:
                        if comp.kind in {"mmproj", "vision"} and (
                            not comp.variant_ids or artifact.artifact_id in comp.variant_ids
                        ):
                            resolved_mmproj = comp.path
                            break
                if resolved_mmproj:
                    mmproj_path = Path(resolved_mmproj)
                break

    template_path: Path | None = None
    if config.runtime.chat_template_id:
        if template_registry is not None:
            tpl_rec = template_registry.get_template(config.runtime.chat_template_id)
            if tpl_rec is not None and Path(tpl_rec.path).is_file():
                template_path = Path(tpl_rec.path)
        if template_path is None:
            tpl_candidate = workspace.templates_dir / f"{config.runtime.chat_template_id}.jinja"
            if tpl_candidate.is_file():
                template_path = tpl_candidate

    lora_paths: dict[int, Path] = {}
    for loaded_lora in config.runtime.loaded_loras:
        resolved_lora: Path | None = None
        if lora_registry is not None:
            rec = lora_registry.get_lora(loaded_lora.lora_id)
            if rec is not None and Path(rec.path).is_file():
                resolved_lora = Path(rec.path)
        if resolved_lora is None:
            lora_candidate = workspace.loras_dir / f"{loaded_lora.lora_id}.gguf"
            if lora_candidate.is_file():
                resolved_lora = lora_candidate
        if resolved_lora is None:
            raise FileNotFoundError(
                f"LoRA {loaded_lora.lora_id!r} (config {config.config_id!r}, id={loaded_lora.id}) not found on disk"
            )
        lora_paths[loaded_lora.id] = resolved_lora

    return template_path, lora_paths, mmproj_path


def resolve_cuda_visible_devices(
    config: RunConfig,
    hw: HardwareProfile,
    *,
    requires_integer_cuda_mask: bool = False,
) -> str | None:
    """Resolve `CUDA_VISIBLE_DEVICES` as `GPU-<uuid>` list or validated integer ordinals."""
    if not config.placement.gpus:
        return None
    if not requires_integer_cuda_mask:
        return ",".join(binding.gpu_uuid for binding in config.placement.gpus)

    # Map GPU UUIDs to validated PCI_BUS_ID-ordered ordinal indices
    pci_sorted = sorted(hw.gpus, key=lambda g: g.pci_bus_id)
    ordinal_by_uuid = {g.gpu_uuid: idx for idx, g in enumerate(pci_sorted)}
    indices: list[str] = []
    for binding in config.placement.gpus:
        if binding.gpu_uuid not in ordinal_by_uuid:
            raise RuntimeError(
                f"Cannot resolve integer CUDA ordinal for missing GPU UUID {binding.gpu_uuid}"
            )
        indices.append(str(ordinal_by_uuid[binding.gpu_uuid]))
    return ",".join(indices)


def build_worker_env(
    config: RunConfig,
    hw: HardwareProfile,
    workspace: Workspace,
    launch_spec: LaunchSpec,
    *,
    requires_integer_cuda_mask: bool = False,
    sandboxed: bool = False,
    run_dir: Path | None = None,
    sandbox_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a strict allowlisted worker environment (zero host/control-plane secret leakage)."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CHASSIS_CONFIG_ID": config.config_id,
    }

    if os.name == "posix":
        if sandboxed:
            env["CUDA_CACHE_PATH"] = "/tmp/cuda-cache"
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"
        env["HOME"] = "/tmp" if sandboxed else str((run_dir / "home") if run_dir else workspace.runtime_dir)
        env["TMPDIR"] = "/tmp" if sandboxed else str((run_dir / "tmp") if run_dir else workspace.runtime_dir)
        env["XDG_CACHE_HOME"] = "/tmp/cache" if sandboxed else str(workspace.cache_dir)
    else:
        for win_key in _WINDOWS_SYSTEM_ENV_ALLOWLIST:
            if val := os.environ.get(win_key):
                env[win_key] = val
        for env_key, env_val in os.environ.items():
            if env_key.upper().startswith("CUDA_PATH_V") and env_val:
                env[env_key] = env_val
        tmp_val = str((run_dir / "tmp") if run_dir else workspace.runtime_dir)
        env["TEMP"] = tmp_val
        env["TMP"] = tmp_val

    cuda_devices = resolve_cuda_visible_devices(
        config,
        hw,
        requires_integer_cuda_mask=requires_integer_cuda_mask,
    )
    if cuda_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""

    for key, value in launch_spec.env_overrides.items():
        if key.upper().strip() in _PROTECTED_ENV_KEYS:
            continue
        if _is_allowed_extra_env_key(key):
            env[key] = str(value)

    if sandboxed and sandbox_env:
        for key, value in sandbox_env.items():
            if key.upper().strip() in _PROTECTED_ENV_KEYS:
                continue
            if _is_allowed_extra_env_key(key):
                env.setdefault(key, str(value))

    for key, value in config.runtime.extra_env.items():
        upper = key.upper().strip()
        if upper in _PROTECTED_ENV_KEYS:
            raise ValueError(
                f"Protected worker environment variable cannot be overridden in config.runtime.extra_env: {key!r}"
            )
        if not _is_allowed_extra_env_key(key):
            raise ValueError(f"Disallowed worker environment variable in config.runtime.extra_env: {key!r}")
        env[key] = str(value)

    return env


def _synthesize_files(synth_dir: Path, files: dict[str, str]) -> list[Path]:
    written: list[Path] = []
    if not files:
        return written
    synth_root = synth_dir.resolve()
    synth_root.mkdir(parents=True, exist_ok=True)
    for relpath, content in files.items():
        target = (synth_root / relpath).resolve()
        try:
            target.relative_to(synth_root)
        except ValueError as exc:
            raise ValueError(f"Synthesized config path {relpath!r} escapes synth_dir") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


def _make_short_run_dir(workspace: Workspace, config_id: str, port: int) -> Path:
    """Create a short path under `data/r/<8hex>` to stay well under AF_UNIX 108-byte limit."""
    digest = hashlib.sha256(f"{config_id}:{port}:{uuid.uuid4().hex}".encode()).hexdigest()[:8]
    run_dir = workspace.runtime_dir / digest
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


async def run_supervised_worker(
    *,
    workspace: Workspace,
    config: RunConfig,
    artifact: ModelArtifact,
    adapter: EngineAdapter,
    binary_path: Path,
    port: int,
    hw: HardwareProfile,
    template_path: Path | None = None,
    lora_paths: dict[int, Path] | None = None,
    prefer_systemd: bool = True,
    grace_s: float = 5.0,
    nvml_timeout_s: float = 7.0,
    nvml_backend: Any | None = None,
    win32_backend: Any | None = None,
    external_stop_event: asyncio.Event | None = None,
    on_started: Any | None = None,
    nonce: str | None = None,
) -> WorkerRunResult:
    """Supervise an inference engine process with containment, optional bwrap bridge, and NVML barrier."""
    run_dir: Path | None = None
    bridge: TcpToUdsBridge | None = None
    handle: LinuxContainmentHandle | WindowsContainmentHandle | None = None
    stop_requested = external_stop_event or asyncio.Event()
    win_stop_thread_flag = threading.Event()
    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []
    snapshotted_pids: set[int] = set()
    nvml_result: NvmlBarrierResult | None = None
    worker_env: dict[str, str] = {}
    exit_code = 0
    containment_mode = "unknown"

    try:
        workspace.ensure_layout()
        run_dir = _make_short_run_dir(workspace, config.config_id, port)
        synth_dir = run_dir / "synth"
        sock_dir = run_dir / "sock"
        (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
        (run_dir / "home").mkdir(parents=True, exist_ok=True)

        use_bwrap = config.sandbox_profile == "linux_bwrap_offline" and os.name == "posix"
        engine_listen_port = INNER_SANDBOX_PORT if use_bwrap else int(port)

        launch_spec = adapter.build_launch_spec(
            config=config,
            artifact=artifact,
            binary_path=binary_path,
            port=engine_listen_port,
            hw=hw,
            synth_dir=synth_dir,
            template_path=template_path,
            lora_paths=lora_paths or {},
        )
        _synthesize_files(synth_dir, launch_spec.synthesized_files)

        adapter_sandbox_env = getattr(adapter, "sandbox_env", None)
        worker_env = build_worker_env(
            config,
            hw,
            workspace,
            launch_spec,
            requires_integer_cuda_mask=adapter.requires_integer_cuda_mask,
            sandboxed=use_bwrap,
            run_dir=run_dir,
            sandbox_env=adapter_sandbox_env if isinstance(adapter_sandbox_env, dict) else None,
        )

        spawn_argv = list(launch_spec.argv)

        if use_bwrap:
            sock_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(sock_dir, 0o700)
            uds_path = sock_dir / "w.sock"
            startup_timeout_s = float(getattr(adapter, "startup_timeout_s", 30))
            bridge = TcpToUdsBridge(
                host_port=port,
                uds_path=uds_path,
                startup_timeout_s=startup_timeout_s,
            )
            await bridge.start()
            manifest_shm_mib = getattr(adapter, "sandbox_shm_mib", None)
            requested_shm = (
                int(manifest_shm_mib) * 1024 * 1024
                if isinstance(manifest_shm_mib, int) and manifest_shm_mib > 0
                else DEFAULT_SANDBOX_SHM_BYTES
            )
            ram_cap_bytes = max(256 * 1024 * 1024, (hw.host_memory.ram_usable_mib // 4) * 1024 * 1024)
            shm_bytes = min(requested_shm, ram_cap_bytes)
            spawn_argv = build_bwrap_argv(
                engine_argv=launch_spec.argv,
                inner_port=engine_listen_port,
                sock_dir=bridge.sock_dir,
                workspace=workspace,
                ro_bind_paths=launch_spec.ro_bind_paths,
                synth_dir=synth_dir if synth_dir.exists() else None,
                shm_size_bytes=shm_bytes,
                startup_timeout_s=startup_timeout_s,
            )

        if os.name == "posix":
            for sig in (signal.SIGTERM, signal.SIGINT):
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    loop.add_signal_handler(sig, stop_requested.set)
                    installed_signals.append(sig)

        if os.name == "nt" or win32_backend is not None:
            handle = spawn_windows_contained(
                spawn_argv,
                env=worker_env,
                config_id=config.config_id,
                port=port,
                cwd=launch_spec.working_dir,
                win32_backend=win32_backend,
                nonce=nonce,
            )
            containment_mode = handle.mode
            handle.start_stop_listener(
                lambda: loop.call_soon_threadsafe(stop_requested.set),
                win_stop_thread_flag,
            )
        else:
            handle = spawn_linux_contained(
                spawn_argv,
                env=worker_env,
                config_id=config.config_id,
                port=port,
                cwd=launch_spec.working_dir,
                prefer_systemd=prefer_systemd,
                env_dir=run_dir,
            )
            containment_mode = handle.mode

        if on_started is not None:
            res = on_started(handle)
            if asyncio.iscoroutine(res):
                await res

        last_known_identities: dict[int, ProcessIdentity] = {
            pid: capture_process_identity(pid) for pid in handle.snapshot_pids()
        }
        ticks = 0
        while True:
            rc = handle.poll()
            if rc is not None:
                exit_code = int(rc)
                # Merge any still-alive descendants with last known PIDs before running NVML barrier
                for pid in handle.snapshot_pids():
                    last_known_identities.setdefault(pid, capture_process_identity(pid))
                snapshotted_pids = set(last_known_identities.keys()) | snapshot_host_pids(
                    handle.pid,
                    unit_name=getattr(handle, 'unit_name', None),
                    cgroup_procs_path=handle.cgroup_procs_path
                    if getattr(handle, 'mode', None) == 'systemd_user_scope'
                    else None,
                )
                break
            if stop_requested.is_set():
                # Snapshot all descendant host PIDs BEFORE issuing termination signals
                for pid in handle.snapshot_pids():
                    last_known_identities.setdefault(pid, capture_process_identity(pid))
                snapshotted_pids = set(last_known_identities.keys()) | snapshot_host_pids(
                    handle.pid,
                    unit_name=getattr(handle, 'unit_name', None),
                    cgroup_procs_path=handle.cgroup_procs_path
                    if getattr(handle, 'mode', None) == 'systemd_user_scope'
                    else None,
                )
                if isinstance(handle, LinuxContainmentHandle):
                    await asyncio.to_thread(
                        handle.terminate_gracefully,
                        grace_s=grace_s,
                        snapshotted_pids=snapshotted_pids,
                        pid_identities=last_known_identities,
                    )
                else:
                    await asyncio.to_thread(
                        handle.terminate_gracefully,
                        grace_s=grace_s,
                        snapshotted_pids=snapshotted_pids,
                    )
                exit_code = 0
                break
            ticks += 1
            if ticks % 10 == 0:
                # Prune exited/reused PIDs and capture newly spawned descendants
                live_identities: dict[int, ProcessIdentity] = {
                    pid: ident
                    for pid, ident in last_known_identities.items()
                    if is_pid_alive(pid, expected_start_time=ident.start_time)
                }
                for pid in handle.snapshot_pids():
                    if pid not in live_identities:
                        live_identities[pid] = capture_process_identity(pid)
                last_known_identities = live_identities
            await asyncio.sleep(0.05)

        if not snapshotted_pids:
            snapshotted_pids = {handle.pid}

        target_gpu_uuids = [g.gpu_uuid for g in config.placement.gpus]
        nvml_result = await asyncio.to_thread(
            wait_for_nvml_vram_release,
            snapshotted_pids,
            target_gpu_uuids,
            timeout_s=nvml_timeout_s,
            nvml_backend=nvml_backend,
        )
        # Never return exit 0 to llama-swap if GPU VRAM was NOT released before timeout!
        if nvml_result.timed_out or not nvml_result.released:
            exit_code = 125
    finally:
        win_stop_thread_flag.set()
        for sig in installed_signals:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
        if handle is not None:
            if handle.poll() is None:
                snap = handle.snapshot_pids()
                await asyncio.to_thread(handle.terminate_gracefully, grace_s=grace_s, snapshotted_pids=snap)
            if isinstance(handle, WindowsContainmentHandle):
                handle.close()
        if bridge is not None:
            await bridge.stop()
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)

    return WorkerRunResult(
        exit_code=exit_code,
        containment_mode=containment_mode,
        sanitized_env=worker_env,
        snapshotted_pids=snapshotted_pids,
        nvml_result=nvml_result,
        run_dir_cleaned=run_dir is None or not run_dir.exists(),
    )


def _find_artifact_by_id(workspace: Workspace, store: ConfigStore, artifact_id: str) -> ModelArtifact:
    """Resolve any supported model artifact across managed `data/models/` and zero-copy external roots."""
    art_reg = ArtifactRegistry(workspace, store)
    found = art_reg.get_artifact(artifact_id)
    if found is not None:
        return found
    # Rescan once in case artifact was added after last index cache refresh
    for art in art_reg.scan(compute_sha256=False):
        if art.artifact_id == artifact_id or art.sha256 == artifact_id:
            return art
    # Direct path fallback if artifact_id is an existing GGUF file path
    candidate = Path(artifact_id)
    if candidate.is_file() and candidate.suffix.lower() == ".gguf":
        return inspect_gguf_artifact(candidate, compute_sha256=False)
    raise FileNotFoundError(f"Model artifact {artifact_id!r} not found across managed or external roots")


@asynccontextmanager
async def spawn_ephemeral_worker(
    spec: WorkerSpecFile,
    *,
    port: int,
    chassis_home: Path | None = None,
    grace_s: float = 15.0,
    nonce: str | None = None,
    log_path: Path | None = None,
) -> AsyncIterator[asyncio.subprocess.Process]:
    """Spawn `chassis _worker --spec-file <tmp>` in a subprocess and tear it down cleanly."""
    fd, raw_spec_path = tempfile.mkstemp(prefix="chassis-worker-spec-", suffix=".json")
    spec_path = Path(raw_spec_path)
    proc: asyncio.subprocess.Process | None = None
    log_fh = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(spec.model_dump_json())
        cmd = [
            sys.executable,
            "-m",
            "chassis.cli.main",
            "_worker",
            "--config",
            spec.config.config_id,
            "--port",
            str(int(port)),
            "--spec-file",
            str(spec_path),
        ]
        if chassis_home is not None:
            cmd.extend(["--chassis-home", str(chassis_home)])
        if not spec.prefer_systemd:
            cmd.append("--no-systemd")
        if nonce:
            cmd.extend(["--nonce", nonce])

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("ab")
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_fh,
                stderr=asyncio.subprocess.STDOUT,
            )
        else:
            proc = await asyncio.create_subprocess_exec(*cmd)
        yield proc
    finally:
        if proc is not None and proc.returncode is None:
            if os.name == "nt":
                stop_cmd = [
                    sys.executable,
                    "-m",
                    "chassis.cli.main",
                    "_worker-stop",
                    "--config",
                    spec.config.config_id,
                    "--port",
                    str(int(port)),
                ]
                if nonce:
                    stop_cmd.extend(["--nonce", nonce])
                if chassis_home is not None:
                    stop_cmd.extend(["--chassis-home", str(chassis_home)])
                with contextlib.suppress(Exception):
                    stopper = await asyncio.create_subprocess_exec(*stop_cmd)
                    await asyncio.wait_for(stopper.wait(), timeout=max(1.0, grace_s))
            else:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=max(0.5, grace_s))
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
        with contextlib.suppress(OSError):
            spec_path.unlink(missing_ok=True)
        if log_fh is not None:
            with contextlib.suppress(OSError):
                log_fh.close()


def _fallback_hardware_profile() -> HardwareProfile:
    """Minimal hardware profile when skipping eager NVML probe in `_worker` startup."""
    return HardwareProfile(
        os_name="Windows" if os.name == "nt" else "Linux",
        gpus=[],
        host_memory=HostMemoryInfo(
            ram_total_mib=0,
            ram_usable_mib=0,
            ram_available_mib=0,
        ),
    )


async def run_worker_from_cli(
    *,
    config_id: str,
    port: int,
    chassis_home: Path | None = None,
    spec_file: Path | None = None,
    prefer_systemd: bool = True,
    nonce: str | None = None,
) -> int:
    """Entrypoint executed by `chassis _worker --config <id> --port <port>`."""
    workspace = Workspace(chassis_home)
    store = ConfigStore(workspace)
    settings = store.load_settings()
    registry = build_registry(workspace, allow_python_hooks=settings.allow_engine_python_hooks)

    if spec_file is not None:
        spec = WorkerSpecFile.model_validate(read_json(spec_file))
        adapter = registry.get(spec.config.engine_component)
        hw: HardwareProfile | None = None
        if adapter.requires_integer_cuda_mask:
            hw = probe_hardware(settings)
        if hw is None or not hw.gpus:
            hw = store.load_hardware() or hw or _fallback_hardware_profile()
        result = await run_supervised_worker(
            workspace=workspace,
            config=spec.config,
            artifact=spec.artifact,
            adapter=adapter,
            binary_path=Path(spec.binary_path),
            port=port,
            hw=hw,
            template_path=Path(spec.template_path) if spec.template_path else None,
            lora_paths={int(k): Path(v) for k, v in spec.lora_paths.items()},
            prefer_systemd=spec.prefer_systemd and prefer_systemd,
            nonce=nonce or spec.nonce,
        )
        return result.exit_code

    config = store.load_config(config_id)
    if config is None:
        raise FileNotFoundError(f"Config {config_id!r} not found in {workspace.configs_dir}")

    lock = store.load_upstream_lock()
    binary_path = workspace.resolve_component_binary(lock, config.engine_component)
    artifact = _find_artifact_by_id(workspace, store, config.artifact_id)
    adapter = registry.get(config.engine_component)

    # Skip eager probe_hardware() unless the adapter requires integer CUDA ordinals,
    # keeping pynvml lazy-imported only during teardown.
    hw = None
    if adapter.requires_integer_cuda_mask:
        hw = probe_hardware(settings)
    if hw is None or not hw.gpus:
        hw = store.load_hardware() or hw or _fallback_hardware_profile()

    template_path, lora_paths, mmproj_path = resolve_config_launch_assets(
        config,
        artifact,
        config_store=store,
        template_registry=ChatTemplateRegistry(workspace),
        lora_registry=LoraRegistry(workspace),
    )
    if mmproj_path is not None and not artifact.mmproj_path:
        artifact = artifact.model_copy(update={"mmproj_path": str(mmproj_path)})
    _lora_errors = validate_config_lora_binding(
        config,
        artifact,
        adapter,
        {rec.lora_id: rec for rec in LoraRegistry(workspace).list_loras()},
    )
    if _lora_errors:
        raise ValueError(f"LoRA binding errors for config {config.config_id!r}: " + "; ".join(_lora_errors))

    result = await run_supervised_worker(
        workspace=workspace,
        config=config,
        artifact=artifact,
        adapter=adapter,
        binary_path=binary_path,
        port=port,
        hw=hw,
        template_path=template_path,
        lora_paths=lora_paths,
        prefer_systemd=prefer_systemd,
        nonce=nonce,
    )
    return result.exit_code
