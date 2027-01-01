"""Linux `bwrap --unshare-net` sandbox builder and host-side zero-buffer TCP <-> UDS bridge."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

from chassis.core.workspace import Workspace
from chassis.worker import sandbox_init
from chassis.worker.sandbox_init import (
    bridge_streams,
    close_writer,
    connect_with_retry,
    shutdown_bridge_server,
)

SANDBOX_SOCK_DIR = "/run/chassis"
SANDBOX_UDS_PATH = f"{SANDBOX_SOCK_DIR}/w.sock"
DEFAULT_TMPFS_SIZE_BYTES = 1073741824  # 1 GiB
MAX_UDS_PATH_BYTES = 95


def _add_system_mount(args: list[str], path_str: str) -> None:
    p = Path(path_str)
    if os.path.islink(p):
        target = os.readlink(p)
        args.extend(["--symlink", target, path_str])
    elif p.exists():
        args.extend(["--ro-bind", path_str, path_str])


def _discover_nvidia_dev_nodes() -> list[str]:
    dev_dir = Path("/dev")
    if not dev_dir.is_dir():
        return []
    nodes: list[str] = []
    for entry in sorted(dev_dir.glob("nvidia*")):
        nodes.append(str(entry))
    return nodes


def _select_sandbox_python(workspace: Workspace) -> str:
    """Prefer confined CHASSIS_HOME/data/python interpreter if installed, else fall back to sys.executable."""
    if workspace.python_dir.is_dir():
        for candidate in sorted(workspace.python_dir.glob("*/bin/python3")):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
    return sys.executable


def _collect_python_ro_binds(workspace: Workspace, python_exe: str) -> list[str]:
    """Collect minimal read-only binds needed to run `sandbox_init.py` directly inside bwrap."""
    binds: list[str] = []
    if workspace.python_dir.exists():
        binds.append(str(workspace.python_dir.resolve()))
    # Only bind host sys.prefix / sys.base_prefix when falling back from confined data/python
    if not Path(python_exe).resolve().is_relative_to(workspace.python_dir.resolve()):
        for prefix in (sys.base_prefix, sys.prefix):
            if prefix and Path(prefix).exists():
                binds.append(str(Path(prefix).resolve()))
    # Bind only sandbox_init.py's parent directory so zero PYTHONPATH is required
    sandbox_init_dir = Path(sandbox_init.__file__).resolve().parent
    if sandbox_init_dir.exists():
        binds.append(str(sandbox_init_dir))
    return list(dict.fromkeys(binds))


def _resolve_privileged_binaries() -> list[str]:
    """Return realpath-resolved `sudo`, `su`, `pkexec`, and `doas` files to mask with /dev/null."""
    masked: list[str] = []
    for name in ("sudo", "su", "pkexec", "doas"):
        found = shutil.which(name)
        if found:
            resolved = Path(found).resolve()
            if resolved.is_file():
                masked.append(str(resolved))
    return list(dict.fromkeys(masked))


def _discover_symlink_target_dirs(root: Path, max_depth: int = 2) -> list[Path]:
    """Inspect symlinks up to `max_depth` under `root` and return external target directories to bind.

    Handles Hugging Face snapshot layouts where `snapshots/<rev>/<file>` symlinks into `../../blobs/<sha>`.
    Returned directories MUST still be validated against protected/forbidden prefixes by the caller.
    """
    results: list[Path] = []

    def _record_target(raw_entry: Path) -> None:
        try:
            target = raw_entry.resolve(strict=True)
        except OSError:
            return
        if target == root or root in target.parents:
            return
        if target.is_file():
            # Prefer binding the HF `blobs/` directory when the symlink lands inside it.
            candidate = target.parent
            if candidate.name == "blobs":
                results.append(candidate)
            elif candidate.parent.name == "blobs":
                results.append(candidate.parent)
            else:
                results.append(candidate)
        elif target.is_dir():
            results.append(target)

    if root.is_symlink():
        _record_target(root)
        return results

    if not root.is_dir():
        return results

    def _walk(current: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            with os.scandir(current) as it:
                for entry in it:
                    entry_path = Path(entry.path)
                    if entry.is_symlink():
                        _record_target(entry_path)
                    elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                        _walk(entry_path, depth + 1)
        except OSError:
            return

    _walk(root, 1)
    return results


def _select_short_uds_base_dir() -> Path:
    """Return a 0700 base directory short enough for AF_UNIX sockets."""
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        xdg_path = Path(xdg_runtime)
        if xdg_path.is_dir() and os.access(xdg_path, os.W_OK | os.X_OK):
            candidate = xdg_path / "chassis-uds"
            if len(str(candidate / "s-XXXXXXXX" / "w.sock").encode("utf-8")) <= MAX_UDS_PATH_BYTES:
                return candidate
    return Path(f"/tmp/chassis-uds-{os.getuid()}")


def resolve_uds_path(uds_path: Path) -> tuple[Path, Path | None]:
    """Return `(effective_uds_path, temp_dir_to_clean)` respecting the AF_UNIX path length limit."""
    uds_path = Path(uds_path)
    if len(str(uds_path).encode("utf-8")) <= MAX_UDS_PATH_BYTES:
        return uds_path, None

    base_dir = _select_short_uds_base_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(base_dir, 0o700)
    temp_dir = Path(tempfile.mkdtemp(prefix="s-", dir=str(base_dir)))
    with contextlib.suppress(OSError):
        os.chmod(temp_dir, 0o700)
    return temp_dir / "w.sock", temp_dir


def build_bwrap_argv(
    *,
    engine_argv: list[str],
    inner_port: int,
    sock_dir: Path,
    workspace: Workspace,
    ro_bind_paths: list[str],
    synth_dir: Path | None = None,
    shm_size_bytes: int | None = None,
    tmpfs_size_bytes: int = DEFAULT_TMPFS_SIZE_BYTES,
    startup_timeout_s: float = 30.0,
    cuda_cache_path: str = "/tmp/cuda-cache",
) -> list[str]:
    """Construct the `bwrap --unshare-net` argv wrapping `sandbox_init.py` and the engine."""
    bwrap_bin = shutil.which("bwrap")
    if bwrap_bin is None:
        raise FileNotFoundError("bubblewrap ('bwrap') is not installed on PATH")

    args: list[str] = [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
    ]

    # Base read-only OS filesystem (handles usr-merged symlinks cleanly)
    for sys_path in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32"):
        _add_system_mount(args, sys_path)

    for etc_path in (
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/ld.so.conf.d",
        "/etc/alternatives",
        "/etc/passwd",
        "/etc/group",
        "/etc/localtime",
    ):
        if Path(etc_path).exists():
            args.extend(["--ro-bind", etc_path, etc_path])

    args.extend(["--dev", "/dev", "--proc", "/proc"])
    if Path("/sys/bus/pci").exists():
        args.extend(["--ro-bind", "/sys/bus/pci", "/sys/bus/pci"])
    if tmpfs_size_bytes > 0:
        args.extend(["--size", str(int(tmpfs_size_bytes)), "--tmpfs", "/tmp"])
    else:
        args.extend(["--tmpfs", "/tmp"])
    # Must come AFTER `--tmpfs /tmp`, otherwise /tmp shadows the cuda-cache tmpfs.
    args.extend(["--tmpfs", cuda_cache_path, "--setenv", "CUDA_CACHE_PATH", cuda_cache_path])
    if shm_size_bytes is not None and shm_size_bytes > 0:
        args.extend(["--size", str(int(shm_size_bytes)), "--tmpfs", "/dev/shm"])
    else:
        args.extend(["--tmpfs", "/dev/shm"])

    # Mask $HOME and $XDG_RUNTIME_DIR FIRST so subsequent --ro-bind entries can punch exact holes
    home_dir = str(Path.home().resolve())
    args.extend(["--tmpfs", home_dir])

    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime and xdg_runtime != SANDBOX_SOCK_DIR:
        args.extend(["--tmpfs", xdg_runtime])

    # Explicit NVIDIA GPU device pass-through
    for dev_node in _discover_nvidia_dev_nodes():
        args.extend(["--dev-bind", dev_node, dev_node])

    # Mask realpath-resolved sudo/su binaries
    for priv_bin in _resolve_privileged_binaries():
        if Path(priv_bin).exists():
            args.extend(["--ro-bind", "/dev/null", priv_bin])

    # Read-only binds: confined Python, engine binary, model/template/LoRA files, synthesized configs
    python_exe = _select_sandbox_python(workspace)
    all_ro: list[str] = [
        *_collect_python_ro_binds(workspace, python_exe),
        *ro_bind_paths,
    ]
    if synth_dir is not None and synth_dir.exists():
        all_ro.append(str(synth_dir.resolve()))

    # Never accidentally bind config/, data/db/, or CHASSIS_HOME (or any ancestor containing them)
    home_resolved = workspace.root.resolve()
    forbidden_prefixes = (
        workspace.config_dir.resolve(),
        workspace.db_dir.resolve(),
    )

    def _validate_bind_target(resolved: Path) -> None:
        resolved_str = str(resolved)
        if resolved == home_resolved or resolved in home_resolved.parents:
            raise PermissionError(
                f"Refusing to bind-mount path containing CHASSIS_HOME: {resolved_str}"
            )
        if any(
            resolved == fp or fp in resolved.parents or resolved in fp.parents
            for fp in forbidden_prefixes
        ):
            raise PermissionError(
                f"Refusing to bind-mount path overlapping protected directory: {resolved_str}"
            )

    seen: set[str] = set()
    for raw_path in all_ro:
        raw = Path(raw_path)
        resolved = raw.resolve()
        resolved_str = str(resolved)
        if resolved_str not in seen and resolved.exists():
            _validate_bind_target(resolved)
            seen.add(resolved_str)
            args.extend(["--ro-bind", resolved_str, resolved_str])

        # Expand shallow symlinks (e.g. Hugging Face snapshots/<rev>/* -> ../../blobs/<sha>)
        # and validate every discovered target against the same forbidden-prefix checks.
        if raw_path in ro_bind_paths:
            for extra_dir in _discover_symlink_target_dirs(resolved, max_depth=2):
                extra_resolved = extra_dir.resolve()
                extra_str = str(extra_resolved)
                if extra_str in seen or not extra_resolved.exists():
                    continue
                _validate_bind_target(extra_resolved)
                data_resolved = workspace.data_dir.resolve()
                inside_data = extra_resolved == data_resolved or data_resolved in extra_resolved.parents
                is_hf_blobs = extra_resolved.name == "blobs" and extra_resolved.parent in resolved.parents[:3]
                inside_explicit_bind = any(
                    extra_resolved == Path(p).resolve() or Path(p).resolve() in extra_resolved.parents
                    for p in ro_bind_paths
                )
                if not (inside_data or is_hf_blobs or inside_explicit_bind):
                    raise PermissionError(
                        f"Symlink target escapes safe sandbox bounds: {extra_str} (from {resolved_str})"
                    )
                seen.add(extra_str)
                args.extend(["--ro-bind", extra_str, extra_str])

    # Defense-in-depth: if any earlier --ro-bind covers a forbidden directory, mask it with tmpfs.
    for fp in forbidden_prefixes:
        for i in range(len(args) - 2):
            if args[i] == "--ro-bind":
                dst = Path(args[i + 2])
                if dst == fp or dst in fp.parents:
                    args.extend(["--tmpfs", str(fp)])
                    break

    # Mount short-path per-config socket directory read-write for the UDS bridge
    args.extend(["--bind", str(sock_dir.resolve()), SANDBOX_SOCK_DIR])

    # Invoke in-sandbox PID-1 stub directly by absolute script path (zero PYTHONPATH needed)
    sandbox_init_script = str(Path(sandbox_init.__file__).resolve())
    args.extend(
        [
            "--",
            python_exe,
            sandbox_init_script,
            "--uds",
            SANDBOX_UDS_PATH,
            "--inner-port",
            str(inner_port),
            "--startup-timeout",
            str(float(startup_timeout_s)),
            "--",
            *engine_argv,
        ]
    )
    return args


class TcpToUdsBridge:
    """Host-side zero-buffer TCP (`127.0.0.1:port`) <-> UDS (`data/r/<8hex>/sock/w.sock`) bridge."""

    def __init__(
        self,
        host_port: int,
        uds_path: Path,
        host: str = "127.0.0.1",
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.host = host
        self.host_port = int(host_port)
        self.uds_path = Path(uds_path)
        self.effective_uds_path: Path = self.uds_path
        self._temp_uds_dir: Path | None = None
        self.startup_timeout_s = float(startup_timeout_s)
        self._server: asyncio.AbstractServer | None = None
        self._shutdown_event = asyncio.Event()
        self._active_tasks: set[asyncio.Task[None]] = set()

    @property
    def sock_dir(self) -> Path:
        """Directory containing the effective Unix domain socket."""
        return self.effective_uds_path.parent

    async def start(self) -> None:
        self._shutdown_event = asyncio.Event()
        self.effective_uds_path, self._temp_uds_dir = resolve_uds_path(self.uds_path)
        self._server = await asyncio.start_server(
            self._dispatch_tcp_client,
            host=self.host,
            port=self.host_port,
        )

    async def stop(self) -> None:
        await shutdown_bridge_server(self._server, self._active_tasks, self._shutdown_event)
        self._server = None
        if self._temp_uds_dir is not None:
            shutil.rmtree(self._temp_uds_dir, ignore_errors=True)
            self._temp_uds_dir = None

    async def _dispatch_tcp_client(
        self,
        tcp_reader: asyncio.StreamReader,
        tcp_writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._active_tasks.add(task)
        try:
            await self._handle_tcp_client(tcp_reader, tcp_writer)
        finally:
            if task is not None:
                self._active_tasks.discard(task)

    async def _handle_tcp_client(
        self,
        tcp_reader: asyncio.StreamReader,
        tcp_writer: asyncio.StreamWriter,
    ) -> None:
        sock = tcp_writer.get_extra_info("socket")
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        uds_writer: asyncio.StreamWriter | None = None
        try:
            # Retry while bwrap + sandbox_init boots and binds w.sock
            conn = await connect_with_retry(
                lambda: asyncio.open_unix_connection(str(self.effective_uds_path)),
                startup_timeout_s=self.startup_timeout_s,
                client_reader=tcp_reader,
                shutdown_event=self._shutdown_event,
            )
            if conn is None:
                return
            uds_reader, uds_writer = conn

            await bridge_streams(tcp_reader, tcp_writer, uds_reader, uds_writer)
        finally:
            await close_writer(uds_writer)
            await close_writer(tcp_writer)
