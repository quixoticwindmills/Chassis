"""Linux `bwrap --unshare-net` sandbox builder and host-side zero-buffer TCP <-> UDS bridge."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import socket
import sys
from pathlib import Path

from chassis.core.workspace import Workspace

_CHUNK_SIZE = 4096
SANDBOX_SOCK_DIR = "/run/chassis"
SANDBOX_UDS_PATH = f"{SANDBOX_SOCK_DIR}/w.sock"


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
    """Collect minimal read-only binds needed to run `chassis _sandbox-init` inside bwrap."""
    binds: list[str] = []
    if workspace.python_dir.exists():
        binds.append(str(workspace.python_dir.resolve()))
    # Only bind host sys.prefix / sys.base_prefix when falling back from confined data/python
    if not str(Path(python_exe).resolve()).startswith(str(workspace.python_dir.resolve())):
        for prefix in (sys.base_prefix, sys.prefix):
            if prefix and Path(prefix).exists():
                binds.append(str(Path(prefix).resolve()))
    # Include the chassis package directory so sandbox_init can be imported
    pkg_src_root = Path(__file__).resolve().parents[2]
    if pkg_src_root.exists():
        binds.append(str(pkg_src_root))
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


def build_bwrap_argv(
    *,
    engine_argv: list[str],
    inner_port: int,
    sock_dir: Path,
    workspace: Workspace,
    ro_bind_paths: list[str],
    synth_dir: Path | None = None,
    shm_size_bytes: int | None = None,
) -> list[str]:
    """Construct the `bwrap --unshare-net` argv wrapping `chassis _sandbox-init` and the engine."""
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

    args.extend(["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"])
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

    # Never accidentally bind config/ or data/db/
    forbidden_prefixes = (
        workspace.config_dir.resolve(),
        workspace.db_dir.resolve(),
    )
    seen: set[str] = set()
    for raw_path in all_ro:
        resolved = Path(raw_path).resolve()
        resolved_str = str(resolved)
        if resolved_str in seen or not resolved.exists():
            continue
        if any(resolved == fp or fp in resolved.parents for fp in forbidden_prefixes):
            continue
        seen.add(resolved_str)
        args.extend(["--ro-bind", resolved_str, resolved_str])

    # Mount short-path per-slot socket directory read-write for the UDS bridge
    args.extend(["--bind", str(sock_dir.resolve()), SANDBOX_SOCK_DIR])

    # Invoke in-sandbox PID-1 stub (`sandbox_init`) supervising the engine
    args.extend(
        [
            "--",
            python_exe,
            "-m",
            "chassis.worker.sandbox_init",
            "--uds",
            SANDBOX_UDS_PATH,
            "--inner-port",
            str(inner_port),
            "--",
            *engine_argv,
        ]
    )
    return args


class TcpToUdsBridge:
    """Host-side zero-buffer TCP (`127.0.0.1:port`) <-> UDS (`data/r/<8hex>/sock/w.sock`) bridge."""

    def __init__(self, host_port: int, uds_path: Path, host: str = "127.0.0.1") -> None:
        self.host = host
        self.host_port = int(host_port)
        self.uds_path = Path(uds_path)
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_tcp_client,
            host=self.host,
            port=self.host_port,
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                chunk = await reader.read(_CHUNK_SIZE)
                if not chunk:
                    break
                writer.write(chunk)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
            pass
        finally:
            if writer.can_write_eof():
                with contextlib.suppress(OSError):
                    writer.write_eof()

    async def _handle_tcp_client(
        self,
        tcp_reader: asyncio.StreamReader,
        tcp_writer: asyncio.StreamWriter,
    ) -> None:
        sock = tcp_writer.get_extra_info("socket")
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        uds_reader: asyncio.StreamReader | None = None
        uds_writer: asyncio.StreamWriter | None = None
        try:
            # Retry while bwrap + _sandbox-init boots and binds w.sock (~10s)
            last_exc: OSError | None = None
            for _ in range(250):
                try:
                    uds_reader, uds_writer = await asyncio.open_unix_connection(str(self.uds_path))
                    last_exc = None
                    break
                except OSError as exc:
                    last_exc = exc
                    await asyncio.sleep(0.04)
            if last_exc is not None or uds_reader is None or uds_writer is None:
                return

            t1 = asyncio.create_task(self._pipe(tcp_reader, uds_writer))
            t2 = asyncio.create_task(self._pipe(uds_reader, tcp_writer))
            await asyncio.gather(t1, t2, return_exceptions=True)
        finally:
            if uds_writer is not None:
                uds_writer.close()
                with contextlib.suppress(Exception):
                    await uds_writer.wait_closed()
            tcp_writer.close()
            with contextlib.suppress(Exception):
                await tcp_writer.wait_closed()
