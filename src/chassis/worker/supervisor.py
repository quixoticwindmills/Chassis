"""Worker supervisor shim (`chassis _worker`) orchestrating isolation, synthesis, and NVML barrier."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import shutil
import signal
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from chassis.core.config_store import ConfigStore, read_json
from chassis.core.models import HardwareProfile, ModelArtifact, SlotConfig
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter, LaunchSpec
from chassis.engines.registry import build_default_registry
from chassis.hardware.probe import probe_hardware
from chassis.library.artifacts import ArtifactRegistry, inspect_gguf_artifact
from chassis.library.loras import LoraRegistry
from chassis.worker.containment_linux import LinuxContainmentHandle, spawn_linux_contained
from chassis.worker.containment_windows import WindowsContainmentHandle, spawn_windows_contained
from chassis.worker.nvml_barrier import NvmlBarrierResult, wait_for_nvml_vram_release
from chassis.worker.sandbox_linux import TcpToUdsBridge, build_bwrap_argv

INNER_SANDBOX_PORT = 18080
DEFAULT_SANDBOX_SHM_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB /dev/shm for multi-GPU IPC/NCCL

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
    "CHASSIS_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
}
_FORBIDDEN_SUBSTRINGS = ("SECRET", "TOKEN", "API_KEY", "PASSWORD", "PASS", "COOKIE", "AUTH")


class WorkerSpecFile(BaseModel):
    """Serialized launch payload for ephemeral benchmark/canary/lease workers."""

    slot: SlotConfig
    artifact: ModelArtifact
    binary_path: str
    template_path: str | None = None
    lora_paths: dict[int, str] = {}
    prefer_systemd: bool = True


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
    return not any(sub in upper for sub in _FORBIDDEN_SUBSTRINGS)


def resolve_cuda_visible_devices(
    slot: SlotConfig,
    hw: HardwareProfile,
    *,
    requires_integer_cuda_mask: bool = False,
) -> str | None:
    """Resolve `CUDA_VISIBLE_DEVICES` as `GPU-<uuid>` list or validated integer ordinals."""
    if not slot.placement.gpus:
        return None
    if not requires_integer_cuda_mask:
        return ",".join(binding.gpu_uuid for binding in slot.placement.gpus)

    # Map GPU UUIDs to validated PCI_BUS_ID-ordered ordinal indices
    pci_sorted = sorted(hw.gpus, key=lambda g: g.pci_bus_id)
    ordinal_by_uuid = {g.gpu_uuid: idx for idx, g in enumerate(pci_sorted)}
    indices: list[str] = []
    for binding in slot.placement.gpus:
        if binding.gpu_uuid not in ordinal_by_uuid:
            raise RuntimeError(
                f"Cannot resolve integer CUDA ordinal for missing GPU UUID {binding.gpu_uuid}"
            )
        indices.append(str(ordinal_by_uuid[binding.gpu_uuid]))
    return ",".join(indices)


def build_worker_env(
    slot: SlotConfig,
    hw: HardwareProfile,
    workspace: Workspace,
    launch_spec: LaunchSpec,
    *,
    requires_integer_cuda_mask: bool = False,
    sandboxed: bool = False,
    run_dir: Path | None = None,
) -> dict[str, str]:
    """Construct a strict allowlisted worker environment (zero host/control-plane secret leakage)."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CHASSIS_SLOT_ID": slot.slot_id,
    }

    if os.name == "posix":
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"
        env["HOME"] = "/tmp" if sandboxed else str((run_dir / "home") if run_dir else workspace.runtime_dir)
        env["TMPDIR"] = "/tmp" if sandboxed else str((run_dir / "tmp") if run_dir else workspace.runtime_dir)
        env["XDG_CACHE_HOME"] = "/tmp/cache" if sandboxed else str(workspace.cache_dir)
    else:
        for win_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PROGRAMFILES"):
            if val := os.environ.get(win_key):
                env[win_key] = val
        tmp_val = str((run_dir / "tmp") if run_dir else workspace.runtime_dir)
        env["TEMP"] = tmp_val
        env["TMP"] = tmp_val

    cuda_devices = resolve_cuda_visible_devices(
        slot,
        hw,
        requires_integer_cuda_mask=requires_integer_cuda_mask,
    )
    if cuda_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devices

    for key, value in launch_spec.env_overrides.items():
        if _is_allowed_extra_env_key(key):
            env[key] = str(value)

    for key, value in slot.runtime.extra_env.items():
        if not _is_allowed_extra_env_key(key):
            raise ValueError(f"Disallowed worker environment variable in slot.runtime.extra_env: {key!r}")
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


def _make_short_run_dir(workspace: Workspace, slot_id: str, port: int) -> Path:
    """Create a short path under `data/r/<8hex>` to stay well under AF_UNIX 108-byte limit."""
    digest = hashlib.sha256(f"{slot_id}:{port}:{uuid.uuid4().hex}".encode()).hexdigest()[:8]
    run_dir = workspace.runtime_dir / digest
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


async def run_supervised_worker(
    *,
    workspace: Workspace,
    slot: SlotConfig,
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
) -> WorkerRunResult:
    """Supervise an inference engine process with containment, optional bwrap bridge, and NVML barrier."""
    workspace.ensure_layout()
    run_dir = _make_short_run_dir(workspace, slot.slot_id, port)
    synth_dir = run_dir / "synth"
    sock_dir = run_dir / "sock"
    (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
    (run_dir / "home").mkdir(parents=True, exist_ok=True)

    use_bwrap = slot.sandbox_profile == "linux_bwrap_offline" and os.name == "posix"
    engine_listen_port = INNER_SANDBOX_PORT if use_bwrap else int(port)

    launch_spec = adapter.build_launch_spec(
        slot=slot,
        artifact=artifact,
        binary_path=binary_path,
        port=engine_listen_port,
        hw=hw,
        synth_dir=synth_dir,
        template_path=template_path,
        lora_paths=lora_paths or {},
    )
    _synthesize_files(synth_dir, launch_spec.synthesized_files)

    worker_env = build_worker_env(
        slot,
        hw,
        workspace,
        launch_spec,
        requires_integer_cuda_mask=adapter.requires_integer_cuda_mask,
        sandboxed=use_bwrap,
        run_dir=run_dir,
    )

    bridge: TcpToUdsBridge | None = None
    spawn_argv = list(launch_spec.argv)

    if use_bwrap:
        sock_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(sock_dir, 0o700)
        uds_path = sock_dir / "w.sock"
        bridge = TcpToUdsBridge(host_port=port, uds_path=uds_path)
        await bridge.start()
        shm_bytes = min(
            DEFAULT_SANDBOX_SHM_BYTES,
            max(256 * 1024 * 1024, (hw.host_memory.ram_usable_mib // 4) * 1024 * 1024),
        )
        spawn_argv = build_bwrap_argv(
            engine_argv=launch_spec.argv,
            inner_port=engine_listen_port,
            sock_dir=sock_dir,
            workspace=workspace,
            ro_bind_paths=launch_spec.ro_bind_paths,
            synth_dir=synth_dir if synth_dir.exists() else None,
            shm_size_bytes=shm_bytes,
        )

    handle: LinuxContainmentHandle | WindowsContainmentHandle | None = None
    stop_requested = external_stop_event or asyncio.Event()
    win_stop_thread_flag = threading.Event()
    loop = asyncio.get_running_loop()

    installed_signals: list[signal.Signals] = []
    if os.name == "posix":
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, stop_requested.set)
                installed_signals.append(sig)

    snapshotted_pids: set[int] = set()
    nvml_result: NvmlBarrierResult | None = None
    exit_code = 0
    containment_mode = "unknown"

    try:
        if os.name == "nt" or win32_backend is not None:
            handle = spawn_windows_contained(
                spawn_argv,
                env=worker_env,
                slot_id=slot.slot_id,
                port=port,
                cwd=launch_spec.working_dir,
                win32_backend=win32_backend,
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
                slot_id=slot.slot_id,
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

        last_known_pids: set[int] = handle.snapshot_pids()
        ticks = 0
        while True:
            rc = handle.poll()
            if rc is not None:
                exit_code = int(rc)
                # Merge any still-alive descendants with last known PIDs before running NVML barrier
                snapshotted_pids = last_known_pids | handle.snapshot_pids()
                break
            if stop_requested.is_set():
                # Snapshot all descendant host PIDs BEFORE issuing termination signals
                snapshotted_pids = last_known_pids | handle.snapshot_pids()
                await asyncio.to_thread(
                    handle.terminate_gracefully,
                    grace_s=grace_s,
                    snapshotted_pids=snapshotted_pids,
                )
                exit_code = 0
                break
            ticks += 1
            if ticks % 10 == 0:
                last_known_pids |= handle.snapshot_pids()
            await asyncio.sleep(0.05)

        if not snapshotted_pids:
            snapshotted_pids = {handle.pid}

        target_gpu_uuids = [g.gpu_uuid for g in slot.placement.gpus]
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
        if handle is not None and handle.poll() is None:
            snap = handle.snapshot_pids()
            handle.terminate_gracefully(grace_s=grace_s, snapshotted_pids=snap)
        if bridge is not None:
            await bridge.stop()
        shutil.rmtree(run_dir, ignore_errors=True)

    return WorkerRunResult(
        exit_code=exit_code,
        containment_mode=containment_mode,
        sanitized_env=worker_env,
        snapshotted_pids=snapshotted_pids,
        nvml_result=nvml_result,
        run_dir_cleaned=not run_dir.exists(),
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


async def run_worker_from_cli(
    *,
    slot_id: str,
    port: int,
    chassis_home: Path | None = None,
    spec_file: Path | None = None,
    prefer_systemd: bool = True,
) -> int:
    """Entrypoint executed by `chassis _worker --slot <id> --port <port>`."""
    workspace = Workspace(chassis_home)
    store = ConfigStore(workspace)
    settings = store.load_settings()
    # Always prefer live hardware probe so GPU UUID -> integer ordinal mappings never go stale
    hw = probe_hardware(settings)
    if not hw.gpus:
        cached_hw = store.load_hardware()
        if cached_hw is not None:
            hw = cached_hw
    registry = build_default_registry()

    if spec_file is not None:
        spec = WorkerSpecFile.model_validate(read_json(spec_file))
        adapter = registry.get(spec.slot.engine_component)
        result = await run_supervised_worker(
            workspace=workspace,
            slot=spec.slot,
            artifact=spec.artifact,
            adapter=adapter,
            binary_path=Path(spec.binary_path),
            port=port,
            hw=hw,
            template_path=Path(spec.template_path) if spec.template_path else None,
            lora_paths={int(k): Path(v) for k, v in spec.lora_paths.items()},
            prefer_systemd=spec.prefer_systemd and prefer_systemd,
        )
        return result.exit_code

    slot = store.load_slot(slot_id)
    if slot is None:
        raise FileNotFoundError(f"Slot {slot_id!r} not found in {workspace.slots_dir}")

    lock = store.load_upstream_lock()
    binary_path = workspace.resolve_component_binary(lock, slot.engine_component)
    artifact = _find_artifact_by_id(workspace, store, slot.artifact_id)
    adapter = registry.get(slot.engine_component)

    # Resolve family-level mmproj/vision companion if artifact didn't auto-detect a sibling mmproj
    if slot.runtime.enable_vision and not slot.runtime.mmproj_path and not artifact.mmproj_path:
        families_cfg = store.load_model_families()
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
                    artifact = artifact.model_copy(update={"mmproj_path": resolved_mmproj})
                break

    template_path: Path | None = None
    if slot.runtime.chat_template_id:
        tpl_candidate = workspace.templates_dir / f"{slot.runtime.chat_template_id}.jinja"
        if tpl_candidate.is_file():
            template_path = tpl_candidate

    lora_reg = LoraRegistry(workspace)
    lora_paths: dict[int, Path] = {}
    for loaded_lora in slot.runtime.loaded_loras:
        rec = lora_reg.get_lora(loaded_lora.lora_id)
        if rec is not None and Path(rec.path).exists():
            lora_paths[loaded_lora.id] = Path(rec.path)
            continue
        lora_candidate = workspace.loras_dir / f"{loaded_lora.lora_id}.gguf"
        if lora_candidate.is_file():
            lora_paths[loaded_lora.id] = lora_candidate

    result = await run_supervised_worker(
        workspace=workspace,
        slot=slot,
        artifact=artifact,
        adapter=adapter,
        binary_path=binary_path,
        port=port,
        hw=hw,
        template_path=template_path,
        lora_paths=lora_paths,
        prefer_systemd=prefer_systemd,
    )
    return result.exit_code
